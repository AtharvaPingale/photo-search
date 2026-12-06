"""Quality scoring: exposure, the pairwise model, labelling API, scoring."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.db.session import get_conn
from workers import quality

DIM = 512
MODEL = "fake-clip"


@pytest.fixture(autouse=True)
def _no_stale_head():
    """The trained head is a file in the data dir; don't let one test's leak into another."""
    quality.head_path().unlink(missing_ok=True)
    yield
    quality.head_path().unlink(missing_ok=True)


def _photo(
    conn, sharp: float, clip: float, emb: np.ndarray | None = None, *, with_exposure: bool = True
) -> uuid.UUID:
    pid = uuid.uuid4()
    conn.execute(
        "INSERT INTO photos (id, path, file_hash, sharpness, exposure_clip) VALUES (%s, %s, %s, %s, %s)",
        (pid, f"/x/{pid}.jpg", uuid.uuid4().hex, sharp, clip if with_exposure else None),
    )
    if emb is not None:
        conn.execute(
            "INSERT INTO image_embeddings (photo_id, model, embedding) VALUES (%s, %s, %s)",
            (pid, MODEL, (emb / np.linalg.norm(emb)).tolist()),
        )
    return pid


def _label(conn, ids: list[uuid.UUID], best: int) -> None:
    ls = uuid.uuid4()
    for i, p in enumerate(ids):
        conn.execute(
            "INSERT INTO quality_labels (label_set, photo_id, is_best) VALUES (%s, %s, %s)",
            (ls, p, i == best),
        )


def _make_sets(n: int, signal: str, seed: int = 0) -> None:
    """n labelled bursts of 3. `signal` decides what actually predicts the winner:
    'sharpness' (raw Laplacian variance), or 'embedding' (a hidden direction in the embedding)."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=DIM)
    with get_conn() as conn:
        for _ in range(n):
            ids = []
            best = int(rng.integers(3))
            for i in range(3):
                sharp = float(rng.uniform(20, 200))
                emb = rng.normal(size=DIM) * 0.2
                if signal == "sharpness":
                    sharp = 400.0 if i == best else float(rng.uniform(20, 150))
                else:
                    emb = emb + (direction * 1.0 if i == best else 0)
                ids.append(_photo(conn, sharp, float(rng.uniform(0, 0.2)), emb))
            _label(conn, ids, best)
        conn.commit()


def test_exposure_clip_measures_blown_and_crushed():
    from workers.media import exposure_clip

    assert exposure_clip(Image.new("RGB", (64, 64), (255, 255, 255))) == pytest.approx(1.0)
    assert exposure_clip(Image.new("RGB", (64, 64), (0, 0, 0))) == pytest.approx(1.0)
    assert exposure_clip(Image.new("RGB", (64, 64), (128, 128, 128))) == pytest.approx(0.0)
    half = Image.new("RGB", (64, 64), (128, 128, 128))
    half.paste((255, 255, 255), (0, 0, 32, 64))
    assert exposure_clip(half) == pytest.approx(0.5, abs=0.02)


def test_ingest_stores_exposure(db, tmp_path):
    from tests.conftest import make_photo
    from workers.ingest import scan

    root = tmp_path / "lib"
    make_photo(root / "blown.jpg", (255, 255, 255))
    make_photo(root / "mid.jpg", (128, 128, 128))
    scan([root])
    with get_conn() as conn:
        rows = {
            r["path"].rsplit("/", 1)[-1]: r["exposure_clip"]
            for r in conn.execute("SELECT path, exposure_clip FROM photos")
        }
    assert rows["blown.jpg"] > 0.95
    assert rows["mid.jpg"] < 0.01


def test_backfill_exposure_fills_missing(indexed):
    with get_conn() as conn:
        conn.execute("UPDATE photos SET exposure_clip = NULL")
        conn.commit()
    out = quality.backfill_exposure()
    assert out["computed"] == 6 and out["missing_thumbnail"] == 0
    with get_conn() as conn:
        assert (
            conn.execute("SELECT count(*) AS n FROM photos WHERE exposure_clip IS NULL").fetchone()[
                "n"
            ]
            == 0
        )


def test_model_learns_sharpness_and_generalises(db):
    _make_sets(40, "sharpness")
    sets = quality.load_sets(MODEL)
    assert len(sets) == 40
    cv = quality.cross_val_top1(sets, use_embedding=False, model=MODEL)
    assert np.mean(cv) > 0.9  # held out, not training accuracy


def test_embedding_model_finds_signal_that_base_features_cannot(db):
    _make_sets(60, "embedding")
    sets = quality.load_sets(MODEL)
    base = np.mean(quality.cross_val_top1(sets, use_embedding=False, model=MODEL))
    emb = np.mean(quality.cross_val_top1(sets, use_embedding=True, model=MODEL))
    assert base < 0.6  # chance is 1/3; sharpness carries no information here
    assert emb > 0.85


def test_load_sets_drops_unusable_groups(db):
    with get_conn() as conn:
        ok = [_photo(conn, 100, 0.0), _photo(conn, 50, 0.0)]
        _label(conn, ok, 0)
        missing_exposure = [_photo(conn, 100, 0.0), _photo(conn, 50, 0.0, with_exposure=False)]
        _label(conn, missing_exposure, 0)
        conn.commit()
    assert len(quality.load_sets(MODEL)) == 1


def test_train_refuses_too_few_labels(db):
    _make_sets(5, "sharpness")
    with pytest.raises(ValueError, match="need at least"):
        quality.train()


def test_train_then_score_then_rescore(db):
    _make_sets(30, "sharpness")
    with get_conn() as conn:
        extra = _photo(conn, 300.0, 0.0, np.random.default_rng(1).normal(size=DIM))
        conn.commit()
    info = quality.train(use_embedding=True)
    assert info["n_sets"] == 30 and info["cv_top1"] > 0.8
    assert "w" not in info  # weights stay on disk, not in the summary

    assert quality.score_pending()["scored"] == 30 * 3 + 1
    assert quality.score_pending()["scored"] == 0  # idempotent
    with get_conn() as conn:
        row = conn.execute(
            "SELECT quality, quality_model FROM photos WHERE id = %s", (extra,)
        ).fetchone()
    assert row["quality"] is not None and row["quality_model"] == MODEL

    assert (
        quality.score_pending(rescore=True)["scored"] == 30 * 3 + 1
    )  # retrain -> redo all, and it terminates


def test_changed_pixels_invalidate_quality(db):
    from workers.ingest import clear_derived

    with get_conn() as conn:
        pid = _photo(conn, 100, 0.0)
        conn.execute(
            "UPDATE photos SET quality = 1.5, quality_model = %s WHERE id = %s", (MODEL, pid)
        )
        clear_derived(conn, pid)
        row = conn.execute(
            "SELECT quality, quality_model FROM photos WHERE id = %s", (pid,)
        ).fetchone()
    assert row["quality"] is None and row["quality_model"] is None


# ------------------------------------------------------------------ API


@pytest.fixture
def client(db) -> TestClient:
    from api.main import create_app

    return TestClient(create_app())


def _burst(conn, n: int, gid: int) -> list[uuid.UUID]:
    ids = [_photo(conn, 100 + i, 0.0) for i in range(n)]
    for i, p in enumerate(ids):
        conn.execute(
            "INSERT INTO photo_groups (kind, group_id, photo_id, score, is_best) VALUES ('burst', %s, %s, 1, %s)",
            (gid, p, i == 0),
        )
    return ids


def test_label_flow(client):
    with get_conn() as conn:
        g1, g2 = _burst(conn, 3, 1), _burst(conn, 2, 2)
        _burst(conn, 20, 3)  # too big to label comfortably: never offered
        conn.commit()

    groups = client.get("/api/quality/next", params={"n": 10}).json()
    assert sorted(len(g["photos"]) for g in groups) == [2, 3]
    assert {"photo_id", "thumb_url", "display_url"} <= set(groups[0]["photos"][0])

    r = client.post(
        "/api/quality/labels", json={"best": str(g1[2]), "photo_ids": [str(p) for p in g1]}
    )
    assert r.status_code == 200
    label_set = r.json()["label_set"]

    # labelled groups are no longer offered; the other one still is
    left = client.get("/api/quality/next", params={"n": 10}).json()
    assert [len(g["photos"]) for g in left] == [2]

    # labelling the same photos again is refused until undone
    again = client.post(
        "/api/quality/labels", json={"best": str(g1[0]), "photo_ids": [str(p) for p in g1]}
    )
    assert again.status_code == 409
    assert client.delete(f"/api/quality/labels/{label_set}").json() == {"deleted": True}
    assert client.delete(f"/api/quality/labels/{label_set}").json() == {"deleted": False}
    assert len(client.get("/api/quality/next", params={"n": 10}).json()) == 2

    s = client.get("/api/quality/stats").json()
    assert s["labelled_sets"] == 0 and s["head"] is None and g2


def test_label_validation(client):
    with get_conn() as conn:
        g = _burst(conn, 3, 1)
        conn.commit()
    ids = [str(p) for p in g]
    assert (
        client.post(
            "/api/quality/labels", json={"best": str(uuid.uuid4()), "photo_ids": ids}
        ).status_code
        == 422
    )
    assert (
        client.post("/api/quality/labels", json={"best": ids[0], "photo_ids": ids[:1]}).status_code
        == 422
    )
    ghost = [*ids[:2], str(uuid.uuid4())]
    assert (
        client.post("/api/quality/labels", json={"best": ids[0], "photo_ids": ghost}).status_code
        == 404
    )
    with get_conn() as conn:
        assert conn.execute("SELECT count(*) AS n FROM quality_labels").fetchone()["n"] == 0


def test_labels_survive_regrouping(client):
    """organize renumbers group ids; a label must keep excluding its photos from labelling."""
    with get_conn() as conn:
        g = _burst(conn, 3, 1)
        conn.commit()
    client.post("/api/quality/labels", json={"best": str(g[0]), "photo_ids": [str(p) for p in g]})
    with get_conn() as conn:
        conn.execute("UPDATE photo_groups SET group_id = 99 WHERE kind = 'burst'")
        conn.commit()
    assert client.get("/api/quality/next").json() == []


def test_quality_eval_report(db, tmp_path, monkeypatch):
    from eval import quality_eval

    monkeypatch.setattr(quality_eval, "REPORTS_DIR", tmp_path)
    _make_sets(30, "sharpness")
    out = quality_eval.run(mlflow=False)
    rows = {r["method"]: r for r in out["rows"]}
    assert out["groups"] == 30 and out["chance_top1"] == pytest.approx(1 / 3, abs=0.01)
    assert rows["sharpness (current)"]["top1"] == 1.0  # by construction the winner is far sharper
    assert rows["sharpness (current)"]["sign_test_p"] is None
    assert rows["least clipped exposure"]["top1"] < 0.7  # exposure is random noise here
    assert any(r["method"].startswith("learned: + embedding") for r in out["rows"])
    assert list(tmp_path.glob("*_quality.json")) and list(tmp_path.glob("*_quality.md"))


def test_quality_eval_needs_labels(db):
    from eval import quality_eval

    with pytest.raises(SystemExit):
        quality_eval.run(mlflow=False)
