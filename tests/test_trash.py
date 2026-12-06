"""Trash: moving photos out of the library safely, restoring them, and never losing a file."""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.db.session import get_conn
from tests.conftest import make_photo
from workers import cleanup
from workers.embed import embed_pending
from workers.ingest import scan
from workers.organize import find_duplicates


@pytest.fixture(autouse=True)
def _clean_trash_dir():
    shutil.rmtree(cleanup.trash_root(), ignore_errors=True)
    yield
    shutil.rmtree(cleanup.trash_root(), ignore_errors=True)


@pytest.fixture
def lib(db, tmp_path: Path) -> dict[str, Path]:
    """Two byte-identical copies (a duplicate pair) plus an unrelated photo, indexed."""
    root = tmp_path / "library"
    a = make_photo(root / "a.jpg", (200, 30, 30), pattern=True)
    b = root / "copies" / "b.jpg"
    b.parent.mkdir()
    shutil.copy2(a, b)
    c = make_photo(root / "c.jpg", (30, 30, 200), taken=datetime(2024, 1, 1, 9, 0))
    scan([root])
    embed_pending()
    return {"root": root, "a": a, "b": b, "c": c}


def pid(path: Path) -> uuid.UUID:
    with get_conn() as conn:
        row = conn.execute("SELECT id FROM photos WHERE path = %s", (str(path),)).fetchone()
    assert row, f"{path} is not indexed"
    return row["id"]


def n(table: str) -> int:
    with get_conn() as conn:
        return conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]


def test_trash_moves_file_and_removes_every_trace(lib):
    victim = pid(lib["b"])
    out = cleanup.trash_photos([victim], reason="manual")
    assert out["trashed"] == [str(victim)] and out["failed"] == []

    assert not lib["b"].exists() and lib["a"].exists()
    with get_conn() as conn:
        assert (
            conn.execute("SELECT count(*) AS n FROM photos WHERE id = %s", (victim,)).fetchone()[
                "n"
            ]
            == 0
        )
        assert (
            conn.execute(
                "SELECT count(*) AS n FROM image_embeddings WHERE photo_id = %s", (victim,)
            ).fetchone()["n"]
            == 0
        )
        t = conn.execute("SELECT * FROM trash").fetchone()
    assert t["original_path"] == str(lib["b"]) and t["reason"] == "manual"
    from api.paths import resolve

    assert resolve(t["trash_path"]).exists() and resolve(t["thumb_path"]).exists()
    assert resolve(t["trash_path"]).read_bytes() == lib["a"].read_bytes()  # a verbatim copy


def test_trashed_photo_is_gone_from_search(lib):
    from api.search.engine import SearchRequest, search

    before = {h.photo_id for h in search(SearchRequest(query="red", k=20)).hits}
    victim = pid(lib["b"])
    assert victim in before
    cleanup.trash_photos([victim])
    after = {h.photo_id for h in search(SearchRequest(query="red", k=20)).hits}
    assert victim not in after


def test_restore_round_trip_puts_the_file_back_and_reindexes(lib):
    original_bytes = lib["b"].read_bytes()
    cleanup.trash_photos([pid(lib["b"])])
    with get_conn() as conn:
        tid = conn.execute("SELECT id FROM trash").fetchone()["id"]

    out = cleanup.restore(
        [tid]
    )  # no Redis in tests: indexing is not queued, the photo is still back
    assert out["restored"] == 1 and out["failed"] == [] and out["indexed"] == 1
    assert lib["b"].read_bytes() == original_bytes
    assert n("trash") == 0
    assert not list(cleanup.trash_root().rglob("*.jpg"))  # trash copy and thumbnail cleaned up

    embed_pending()  # what the queue would do
    with get_conn() as conn:
        row = conn.execute(
            "SELECT p.id, (SELECT count(*) FROM image_embeddings e WHERE e.photo_id = p.id) AS emb "
            "FROM photos p WHERE p.path = %s",
            (str(lib["b"]),),
        ).fetchone()
    assert row and row["emb"] == 1


def test_failed_delete_of_original_rolls_everything_back(lib, monkeypatch):
    """If the original can't be deleted (read-only folder), nothing may change: row, file and
    embeddings stay, and no stray copy is left in the trash."""
    victim = pid(lib["b"])
    real_unlink = Path.unlink

    def deny(self, *a, **k):
        if self == lib["b"]:
            raise PermissionError("read-only folder")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", deny)
    out = cleanup.trash_photos([victim])
    monkeypatch.undo()

    assert out["trashed"] == [] and "read-only" in out["failed"][0]["error"]
    assert lib["b"].exists() and pid(lib["b"]) == victim
    assert n("trash") == 0 and n("imports") == 0
    assert not list(cleanup.trash_root().rglob("*.jpg"))
    with get_conn() as conn:
        assert (
            conn.execute(
                "SELECT count(*) AS n FROM image_embeddings WHERE photo_id = %s", (victim,)
            ).fetchone()["n"]
            == 1
        )


def test_refuses_a_file_edited_since_indexing(lib):
    victim = pid(lib["b"])
    make_photo(lib["b"], (10, 200, 10), size=(321, 241))  # different bytes under the same path
    out = cleanup.trash_photos([victim])
    assert out["trashed"] == [] and out["failed"]
    assert lib["b"].exists() and n("trash") == 0


def test_missing_file_and_unknown_id_are_reported_not_fatal(lib):
    gone, good = pid(lib["b"]), pid(lib["c"])
    lib["b"].unlink()
    out = cleanup.trash_photos([gone, uuid.uuid4(), good])
    assert [f["error"] for f in out["failed"]][:2] == [
        "the file is missing on disk",
        "not in the library",
    ]
    assert out["trashed"] == [str(good)]  # the good one still went through


def test_restore_refuses_to_overwrite_a_different_file(lib):
    cleanup.trash_photos([pid(lib["b"])])
    make_photo(lib["b"], (0, 255, 0), size=(100, 100))  # someone put something else there
    other = lib["b"].read_bytes()
    with get_conn() as conn:
        tid = conn.execute("SELECT id FROM trash").fetchone()["id"]
    out = cleanup.restore([tid])
    assert out["restored"] == 0 and "different file" in out["failed"][0]["error"]
    assert lib["b"].read_bytes() == other and n("trash") == 1  # still restorable once resolved


def test_restore_is_idempotent_after_an_interrupted_restore(lib):
    cleanup.trash_photos([pid(lib["b"])])
    with get_conn() as conn:
        t = conn.execute("SELECT * FROM trash").fetchone()
    from api.paths import resolve

    shutil.copy2(
        resolve(t["trash_path"]), lib["b"]
    )  # the file got back but the entry wasn't cleaned
    out = cleanup.restore([t["id"]])
    assert out["restored"] == 1 and n("trash") == 0


def test_backup_folder_does_not_reimport_a_trashed_photo(lib, tmp_path, monkeypatch):
    from api.config import get_settings
    from workers.importer import import_new

    content = lib["a"].read_bytes()
    cleanup.trash_photos([pid(lib["a"]), pid(lib["b"])])  # every copy of that content is gone
    inbox = tmp_path / "phone-backup"
    inbox.mkdir()
    (inbox / "IMG_1.jpg").write_bytes(content)  # ...but the phone backup still has it
    monkeypatch.setattr(get_settings(), "import_dest", lib["root"])
    stats = import_new([inbox], mode="copy", wait_s=0)
    assert not stats.imported and stats.already_seen == 1
    assert not list(lib["root"].rglob("IMG_1*"))


def test_restore_clears_the_trashed_ledger_entry(lib):
    cleanup.trash_photos([pid(lib["b"])])
    with get_conn() as conn:
        tid = conn.execute("SELECT id FROM trash").fetchone()["id"]
    cleanup.restore([tid])
    with get_conn() as conn:
        assert (
            conn.execute("SELECT count(*) AS n FROM imports WHERE status = 'trashed'").fetchone()[
                "n"
            ]
            == 0
        )


def test_purge_by_age_and_all(lib):
    cleanup.trash_photos([pid(lib["b"]), pid(lib["c"])])
    with get_conn() as conn:
        conn.execute(
            "UPDATE trash SET trashed_at = now() - interval '40 days' WHERE original_path = %s",
            (str(lib["c"]),),
        )
        conn.commit()
    assert cleanup.purge(30, dry_run=True)["would_delete"] == 1 and n("trash") == 2
    out = cleanup.purge(30)
    assert out["deleted"] == 1 and n("trash") == 1
    assert cleanup.purge()["deleted"] == 1 and n("trash") == 0
    assert not list(cleanup.trash_root().rglob("*.jpg"))


# ------------------------------------------------------------------ groups


def test_keep_one_trashes_the_rest_and_prunes_the_group(lib):
    find_duplicates()
    with get_conn() as conn:
        g = conn.execute(
            "SELECT group_id, array_agg(photo_id) AS ids FROM photo_groups WHERE kind = 'duplicate' GROUP BY group_id"
        ).fetchone()
    assert g and len(g["ids"]) == 2
    keep = pid(lib["a"])
    out = cleanup.keep_one("duplicate", g["group_id"], keep, g["ids"])
    assert out["trashed"] == [str(pid_) for pid_ in g["ids"] if pid_ != keep] and not out["failed"]
    assert lib["a"].exists() and not lib["b"].exists()
    assert n("photo_groups") == 0  # a group of one is not a group
    with get_conn() as conn:
        assert conn.execute("SELECT reason, keeper_id FROM trash").fetchone() == {
            "reason": "duplicate",
            "keeper_id": keep,
        }


def test_keep_one_refuses_a_stale_or_wrong_group(lib):
    find_duplicates()
    with get_conn() as conn:
        g = conn.execute(
            "SELECT group_id, array_agg(photo_id) AS ids FROM photo_groups WHERE kind = 'duplicate' GROUP BY group_id"
        ).fetchone()
    ids = g["ids"]
    with pytest.raises(cleanup.GroupChanged):  # the page was showing a different membership
        cleanup.keep_one("duplicate", g["group_id"], ids[0], [ids[0], pid(lib["c"])])
    with pytest.raises(cleanup.GroupChanged):  # group ids get renumbered by `organize`
        cleanup.keep_one("duplicate", g["group_id"] + 7, ids[0], ids)
    with pytest.raises(ValueError, match="not in the group"):
        cleanup.keep_one("duplicate", g["group_id"], pid(lib["c"]), ids)
    assert lib["a"].exists() and lib["b"].exists() and n("trash") == 0


def test_cannot_trash_the_keeper(lib):
    with pytest.raises(ValueError, match="keeper"):
        cleanup.trash_photos([pid(lib["a"])], reason="duplicate", keeper_id=pid(lib["a"]))
    with pytest.raises(ValueError, match="not in the library"):
        cleanup.trash_photos([pid(lib["a"])], reason="duplicate", keeper_id=uuid.uuid4())
    assert lib["a"].exists()


def test_group_that_loses_its_pick_gets_a_new_one(lib, tmp_path):
    third = make_photo(lib["root"] / "d.jpg", (200, 30, 30), pattern=True)
    scan([lib["root"]])
    embed_pending()
    find_duplicates()
    with get_conn() as conn:
        best = conn.execute(
            "SELECT photo_id FROM photo_groups WHERE kind = 'duplicate' AND is_best"
        ).fetchone()["photo_id"]
        size = conn.execute(
            "SELECT count(*) AS n FROM photo_groups WHERE kind = 'duplicate'"
        ).fetchone()["n"]
    assert size == 3 and third.exists()
    cleanup.trash_photos([best])
    with get_conn() as conn:
        rows = conn.execute("SELECT is_best FROM photo_groups WHERE kind = 'duplicate'").fetchall()
    assert len(rows) == 2 and sum(r["is_best"] for r in rows) == 1


# ------------------------------------------------------------------ API


@pytest.fixture
def client(db) -> TestClient:
    from api.main import create_app

    return TestClient(create_app())


def test_api_keep_list_thumb_restore(lib, client):
    find_duplicates()
    groups = client.get("/api/groups/duplicate").json()
    assert len(groups) == 1
    g = groups[0]
    ids = [p["photo_id"] for p in g["photos"]]
    keep = next(p["photo_id"] for p in g["photos"] if p["is_best"])

    stale = client.post(
        f"/api/groups/duplicate/{g['group_id']}/keep",
        json={"keep": keep, "photo_ids": [keep, str(pid(lib["c"]))]},
    )
    assert stale.status_code == 409

    r = client.post(
        f"/api/groups/duplicate/{g['group_id']}/keep", json={"keep": keep, "photo_ids": ids}
    )
    assert r.status_code == 200 and len(r.json()["trashed"]) == 1

    t = client.get("/api/trash").json()
    assert t["total"] == 1 and t["bytes"] > 0
    item = t["items"][0]
    assert item["reason"] == "duplicate" and "has_thumb" not in item
    assert client.get(item["thumb_url"]).status_code == 200
    assert client.get(f"/api/trash/{uuid.uuid4()}/thumb").status_code == 404

    back = client.post("/api/trash/restore", json={"ids": [item["id"]]}).json()
    assert back["restored"] == 1
    assert client.get("/api/trash").json()["total"] == 0
    assert lib["a"].exists() and lib["b"].exists()


def test_api_manual_trash_validates(lib, client):
    assert client.post("/api/trash", json={"photo_ids": []}).status_code == 422
    c = pid(lib["c"])
    r = client.post("/api/trash", json={"photo_ids": [str(c)]})
    assert r.status_code == 200 and r.json()["trashed"] == [str(c)]


def test_cli_purge_asks_first_and_deletes_only_on_yes(lib):
    from typer.testing import CliRunner

    from api.cli import app

    cleanup.trash_photos([pid(lib["b"])])
    runner = CliRunner()
    declined = runner.invoke(app, ["trash", "purge", "--all"], input="n\n")
    assert declined.exit_code != 0 and n("trash") == 1  # aborted: nothing deleted
    assert list(cleanup.trash_root().rglob("*_b.jpg"))
    nothing_young = runner.invoke(
        app, ["trash", "purge", "--yes"]
    )  # default is "older than 30 days"
    assert "nothing to purge" in nothing_young.output and n("trash") == 1
    done = runner.invoke(app, ["trash", "purge", "--all", "--yes"])
    assert done.exit_code == 0 and n("trash") == 0
    assert not list(cleanup.trash_root().rglob("*_b.jpg"))


def test_trash_result_carries_ids_that_restore_accepts(lib):
    out = cleanup.trash_photos([pid(lib["b"])])
    assert len(out["trash_ids"]) == 1
    assert cleanup.restore([uuid.UUID(out["trash_ids"][0])])["restored"] == 1


# ------------------------------------------------------------------ regressions from review


def test_keep_refuses_when_the_kept_file_is_gone(lib):
    keep, other = pid(lib["a"]), pid(lib["b"])
    lib["a"].unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        cleanup.trash_photos([other], reason="duplicate", keeper_id=keep)
    assert lib["b"].exists() and n("trash") == 0


def test_keeping_a_symlink_does_not_trash_its_target(lib):
    link = lib["root"] / "link.jpg"
    link.symlink_to(lib["a"])
    scan([lib["root"]])
    out = cleanup.trash_photos([pid(lib["a"])], reason="duplicate", keeper_id=pid(link))
    assert out["trashed"] == [] and "same file" in out["failed"][0]["error"]
    assert link.read_bytes() and n("trash") == 0


def test_failed_restore_leaves_nothing_behind_and_can_be_retried(lib, monkeypatch):
    tid = uuid.UUID(cleanup.trash_photos([pid(lib["b"])])["trash_ids"][0])

    def disk_full(src, dest):
        Path(dest).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copy2", disk_full)
    assert cleanup.restore([tid])["restored"] == 0
    monkeypatch.undo()
    assert list(lib["b"].parent.iterdir()) == []
    assert cleanup.restore([tid])["restored"] == 1


def test_purge_leaves_no_resized_copies(lib, client):
    victim = pid(lib["b"])
    assert client.get(f"/api/photos/{victim}/display").status_code == 200
    assert client.get(f"/api/photos/{victim}/thumb?size=256").status_code == 200
    cleanup.trash_photos([victim])
    cleanup.purge()
    from api.config import get_settings

    assert not list(get_settings().data_dir.rglob(f"{victim}*"))


def test_relink_moves_trash_destinations_too(lib):
    from workers.maintenance import relink

    cleanup.trash_photos([pid(lib["b"])])
    relink(str(lib["root"]), "/mnt/new")
    with get_conn() as conn:
        row = conn.execute("SELECT original_path FROM trash").fetchone()
    assert row["original_path"] == "/mnt/new/copies/b.jpg"


def test_best_shot_labels_survive_trash_and_restore(lib):
    from api.ml.registry import get_image_model_spec
    from workers.quality import load_sets

    keep, other, label_set = pid(lib["a"]), pid(lib["b"]), uuid.uuid4()
    with get_conn() as conn:
        for p in (keep, other):
            conn.execute(
                "INSERT INTO quality_labels (label_set, photo_id, is_best) VALUES (%s, %s, %s)",
                (label_set, p, p == keep),
            )
        conn.commit()
    tid = uuid.UUID(cleanup.trash_photos([other])["trash_ids"][0])
    (s,) = load_sets(get_image_model_spec().name)
    assert len(s.photo_ids) == 2 and s.embed is not None
    cleanup.restore([tid])
    (s,) = load_sets(get_image_model_spec().name)
    assert set(s.photo_ids) == {keep, pid(lib["b"])}
