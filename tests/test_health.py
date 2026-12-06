"""Health dashboard: stage progress, queue depth, storage, backups, and the alert rules."""

from __future__ import annotations

import os
import time
import types
import uuid
from pathlib import Path
from typing import Any

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rq import Queue, Worker

from api import health
from api.config import get_settings
from api.db.session import get_conn

MODEL = "fake-clip"


def noop() -> int:  # an importable job function for RQ
    return 1


@pytest.fixture
def settings(monkeypatch):
    def apply(**kw: str) -> None:
        for k, v in kw.items():
            monkeypatch.setenv(f"PS_{k.upper()}", v)
        get_settings.cache_clear()

    yield apply
    monkeypatch.undo()
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_caches():
    health._usage_cache.clear()
    health._usage_busy.clear()
    health._queue_down = None
    yield
    health._usage_cache.clear()
    health._queue_down = None


def _photo(
    conn,
    name: str,
    *,
    thumb: bool = True,
    error: str | None = None,
    media: str = "image",
    **cols: Any,
) -> uuid.UUID:
    pid = uuid.uuid4()
    conn.execute(
        "INSERT INTO photos (id, path, file_hash, thumb_path, error, media_type) VALUES (%s,%s,%s,%s,%s,%s)",
        (pid, f"/lib/{name}", uuid.uuid4().hex, f"thumbs/{name}" if thumb else None, error, media),
    )
    for k, v in cols.items():
        conn.execute(f"UPDATE photos SET {k} = %s WHERE id = %s", (v, pid))
    return pid


def _embed(conn, pid: uuid.UUID) -> None:
    v = np.random.default_rng(0).normal(size=512)
    conn.execute(
        "INSERT INTO image_embeddings (photo_id, model, embedding) VALUES (%s,%s,%s)",
        (pid, MODEL, (v / np.linalg.norm(v)).tolist()),
    )


def _caption(conn, pid: uuid.UUID, model: str) -> None:
    conn.execute(
        "INSERT INTO captions (photo_id, model, caption) VALUES (%s,%s,'a photo')", (pid, model)
    )


def _ocr(conn, pid: uuid.UUID) -> None:
    conn.execute("INSERT INTO ocr_text (photo_id, engine, text) VALUES (%s,'paddleocr','')", (pid,))


def _stages() -> dict[str, dict[str, Any]]:
    with get_conn() as conn:
        return {s["key"]: s for s in health.stages(conn)}


# ------------------------------------------------------------------ stages


def test_stage_counts_use_the_workers_own_definitions(db, settings):
    settings(caption_backend="florence2", ocr_backend="paddleocr")
    from workers.caption import configured_caption_name

    cap = configured_caption_name()
    assert cap == "florence2:Florence-2-base"
    with get_conn() as conn:
        a = _photo(conn, "a.jpg")  # fully processed
        for f in (_embed, _ocr):
            f(conn, a)
        _caption(conn, a, cap)
        b = _photo(conn, "b.jpg")  # embedded only
        _embed(conn, b)
        _photo(conn, "c.jpg")  # thumbnail only
        _photo(conn, "d.jpg", error="UnidentifiedImageError: bad")  # unreadable: in no total
        _photo(conn, "e.jpg", thumb=False)  # no thumbnail yet
        conn.commit()
    s = _stages()
    assert (s["thumbnails"]["total"], s["thumbnails"]["pending"]) == (
        4,
        1,
    )  # a, b, c, e; the broken one is excluded
    assert (s["embeddings"]["total"], s["embeddings"]["pending"]) == (
        3,
        1,
    )  # a, b, c can be embedded; only c lacks it
    assert (s["captions"]["total"], s["captions"]["pending"]) == (3, 2)
    assert (s["ocr"]["total"], s["ocr"]["pending"]) == (
        2,
        1,
    )  # OCR only looks at photos that already have an embedding
    assert s["embeddings"]["pct"] == pytest.approx(66.7)
    assert s["embeddings"]["done"] == 2 and s["embeddings"]["enabled"]


def test_changing_the_caption_model_makes_old_captions_pending(db, settings):
    settings(caption_backend="florence2")
    with get_conn() as conn:
        p = _photo(conn, "a.jpg")
        _caption(conn, p, "florence2:Some-Older-Model")
        conn.commit()
    assert _stages()["captions"]["pending"] == 1  # captions from another model don't count


def test_disabled_stages_are_marked_off_not_complete(db, settings):
    settings(
        face_roots="[]", caption_backend="none", ocr_backend="none"
    )  # pinned: a developer's .env must not leak in
    s = _stages()
    for key in ("captions", "ocr", "faces", "quality"):
        assert s[key]["enabled"] is False and s[key]["pending"] == 0
    assert s["thumbnails"]["enabled"] and s["embeddings"]["enabled"]


def test_empty_library_reads_as_complete_not_zero_percent(db):
    s = _stages()
    assert s["embeddings"]["total"] == 0 and s["embeddings"]["pct"] == 100.0


def test_faces_only_count_opted_in_folders(db, settings, tmp_path: Path):
    root = tmp_path.resolve()  # the worker resolves symlinks too (/lib is /usr/lib on some systems)
    settings(face_roots=f'["{root / "family"}"]')
    with get_conn() as conn:
        done = _photo(conn, "x")
        conn.execute(
            "UPDATE photos SET path = %s, faces_indexed_at = now() WHERE id = %s",
            (str(root / "family/a.jpg"), done),
        )
        todo = _photo(conn, "y")
        conn.execute(
            "UPDATE photos SET path = %s WHERE id = %s", (str(root / "family/b.jpg"), todo)
        )
        other = _photo(conn, "z")  # outside the opted-in folder: must never show up as pending
        conn.execute("UPDATE photos SET path = %s WHERE id = %s", (str(root / "work/c.jpg"), other))
        sibling = _photo(conn, "w")  # a folder that merely starts with the same letters
        conn.execute(
            "UPDATE photos SET path = %s WHERE id = %s", (str(root / "family-old/d.jpg"), sibling)
        )
        conn.commit()
    f = _stages()["faces"]
    assert f["enabled"] and (f["total"], f["pending"]) == (2, 1)


def test_video_frames_stage(db):
    with get_conn() as conn:
        _photo(conn, "a.mp4", media="video", frames_indexed_at="2025-01-01")
        _photo(conn, "b.mp4", media="video")
        conn.commit()
    v = _stages()["video"]
    assert (v["total"], v["pending"]) == (2, 1)


def test_quality_stage_appears_once_a_head_is_trained(db, monkeypatch):
    from workers import quality

    monkeypatch.setattr(quality, "load_head", lambda: types.SimpleNamespace(model=MODEL))
    with get_conn() as conn:
        scored = _photo(
            conn, "a.jpg", sharpness=10.0, exposure_clip=0.0, quality=1.0, quality_model=MODEL
        )
        unscored = _photo(conn, "b.jpg", sharpness=10.0, exposure_clip=0.0)
        stale = _photo(
            conn,
            "c.jpg",
            sharpness=10.0,
            exposure_clip=0.0,
            quality=1.0,
            quality_model="other-model",
        )
        for p in (scored, unscored, stale):
            _embed(conn, p)
        conn.commit()
    q = _stages()["quality"]
    assert q["enabled"] and (q["total"], q["pending"]) == (3, 2)


def test_errors_are_counted_and_grouped(db):
    with get_conn() as conn:
        for i in range(3):
            _photo(conn, f"bad{i}.jpg", error="UnidentifiedImageError: cannot identify image file")
        _photo(conn, "worse.jpg", error="OSError: " + "x" * 300)
        _photo(conn, "fine.jpg")
        conn.commit()
        e = health.errors(conn)
    assert e["count"] == 4
    assert e["top"][0] == {"error": "UnidentifiedImageError: cannot identify image file", "n": 3}
    assert all(len(t["error"]) <= 120 for t in e["top"])


# ------------------------------------------------------------------ queue


def test_queue_depth_failures_and_workers():
    r = fakeredis.FakeStrictRedis()
    gpu = Queue("gpu", connection=r)
    for _ in range(3):
        gpu.enqueue(noop)
    gpu.failed_job_registry.add(gpu.enqueue(noop), ttl=3600)
    out = health.queue_status(r)
    by = {q["name"]: q for q in out["queues"]}
    assert out["available"] and by["gpu"]["queued"] == 4 and by["gpu"]["failed"] == 1
    assert by["gpu"]["workers"] == 0 and by["ingest"] == {
        "name": "ingest",
        "queued": 0,
        "running": 0,
        "failed": 0,
        "workers": 0,
    }

    Worker([gpu], connection=r).register_birth()
    by = {q["name"]: q for q in health.queue_status(r)["queues"]}
    assert (
        by["gpu"]["workers"] == 1 and by["ingest"]["workers"] == 0
    )  # workers are counted per queue


def test_unreachable_redis_is_reported_quickly_not_hung(settings):
    settings(redis_url="redis://127.0.0.1:1/0")  # nothing listens on port 1
    t = time.time()
    out = health.queue_status()
    assert out["available"] is False and "error" in out
    assert time.time() - t < 4


def test_a_missing_redis_is_remembered_so_polling_stays_fast(settings, monkeypatch):
    import redis

    settings(redis_url="redis://127.0.0.1:1/0")
    attempts = []
    real = redis.Redis.from_url

    def counting(*a, **k):
        attempts.append(1)
        return real(*a, **k)

    monkeypatch.setattr(redis.Redis, "from_url", counting)
    first = health.queue_status()
    again = health.queue_status()
    assert first["available"] is False and again == first
    assert len(attempts) == 1  # the second call did not try to connect

    monkeypatch.setattr(
        health, "_QUEUE_RETRY_S", 0.0
    )  # window over: it must try again, so a Redis that comes up is noticed
    health.queue_status()
    assert len(attempts) == 2


def test_a_working_connection_is_never_served_from_the_failure_cache():
    health._queue_down = (time.time(), {"available": False, "error": "stale"})
    out = health.queue_status(
        fakeredis.FakeStrictRedis()
    )  # an injected connection bypasses the cache
    assert out["available"] is True


# ------------------------------------------------------------------ storage


def test_dir_sizes_groups_by_top_level_and_ignores_symlinks(tmp_path: Path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "x.bin").write_bytes(b"x" * 100)
    (tmp_path / "a" / "b" / "y.bin").write_bytes(b"y" * 50)
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "z.bin").write_bytes(b"z" * 30)
    (tmp_path / "loose.txt").write_bytes(b"l" * 7)
    os.symlink(tmp_path, tmp_path / "a" / "loop")  # would recurse forever if followed
    os.symlink(tmp_path / "c" / "z.bin", tmp_path / "link.bin")
    assert health.dir_sizes(tmp_path) == {"a": 150, "c": 30, "(files)": 7}
    assert health.dir_sizes(tmp_path / "missing") == {}


def test_data_usage_is_cached_then_refreshed(tmp_path: Path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_bytes(b"1" * 10)
    first = health.data_usage(tmp_path, wait=True)
    assert first["total"] == 10 and first["computing"] is False
    (tmp_path / "d" / "g").write_bytes(b"2" * 5)
    assert health.data_usage(tmp_path, wait=True)["total"] == 10  # inside the TTL: no re-walk
    assert health.data_usage(tmp_path, wait=True, ttl_s=0)["total"] == 15  # expired: measured again


def test_data_usage_never_blocks_the_request(tmp_path: Path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_bytes(b"1" * 10)
    first = health.data_usage(
        tmp_path
    )  # nothing cached yet: answers immediately, measures in the background
    assert first["computing"] is True and first["total"] == 0
    for _ in range(50):
        later = health.data_usage(tmp_path)
        if not later["computing"]:
            break
        time.sleep(0.1)
    assert later["computing"] is False and later["total"] == 10


def test_disk_and_database_sections(db):
    d = health.disk()
    assert d["total"] > d["free"] > 0 and 0 < d["free_pct"] < 100
    with get_conn() as conn:
        db_info = health.database(conn)
    assert db_info["bytes"] > 0 and {t["name"] for t in db_info["tables"]} <= {
        *{t["name"] for t in db_info["tables"]}
    }
    assert len(db_info["tables"]) <= 5 and db_info["tables"] == sorted(
        db_info["tables"], key=lambda t: -t["bytes"]
    )


# ------------------------------------------------------------------ backups


def _dump(d: Path, name: str, age_h: float, size: int = 2_000_000) -> None:
    p = d / name
    p.write_bytes(b"\0" * size)
    t = time.time() - age_h * 3600
    os.utime(p, (t, t))


def test_backups_section(tmp_path, settings):
    settings(backups_dir=str(tmp_path / "nope"))
    assert health.backups() == {
        "dir": str(tmp_path / "nope"),
        "exists": False,
        "count": 0,
        "newest": None,
        "total_mb": 0.0,
    }

    d = tmp_path / "b"
    d.mkdir()
    settings(backups_dir=str(d))
    assert health.backups()["count"] == 0 and health.backups()["newest"] is None
    _dump(d, "photos-old.dump", 80)
    _dump(d, "photos-new.dump", 2)
    (d / "photos-x.partial").write_bytes(b"half")  # an interrupted dump is not a backup
    out = health.backups()
    assert out["count"] == 2 and out["newest"]["name"] == "photos-new.dump"
    assert out["newest"]["age_hours"] == pytest.approx(2, abs=0.1) and out[
        "total_mb"
    ] == pytest.approx(4.0)


# ------------------------------------------------------------------ alert rules


def _rep(**over: Any) -> dict[str, Any]:
    """A healthy report; tests change one thing."""
    rep: dict[str, Any] = {
        "stages": [
            {
                "key": "embeddings",
                "label": "Visual embeddings",
                "enabled": True,
                "pending": 0,
                "hint": "photo-search index --queue",
            }
        ],
        "errors": {"count": 0, "top": []},
        "queue": {
            "available": True,
            "queues": [{"name": "gpu", "queued": 0, "running": 0, "failed": 0, "workers": 1}],
        },
        "disk": {"total": 100 * 2**30, "free": 60 * 2**30, "free_pct": 60.0},
        "backups": {"dir": "/b", "exists": True, "count": 3, "newest": {"age_hours": 5.0}},
    }
    rep.update(over)
    return rep


def _keys(rep: dict[str, Any]) -> dict[str, str]:
    return {a["key"]: a["level"] for a in health.alerts(rep)}


def test_a_healthy_system_has_no_alerts():
    assert health.alerts(_rep()) == [] and health.overall([]) == "ok"


def test_queue_alerts():
    def q(**k):
        return {
            "available": True,
            "queues": [{"name": "gpu", "queued": 0, "running": 0, "failed": 0, "workers": 1, **k}],
        }

    assert _keys(_rep(queue=q(queued=5, workers=0))) == {"no-worker-gpu": "problem"}
    assert _keys(_rep(queue=q(queued=5, workers=1))) == {}  # busy and being worked: fine
    assert _keys(_rep(queue=q(failed=2))) == {"failed-gpu": "warn"}
    down = _keys(_rep(queue={"available": False, "error": "ConnectionError"}))
    assert down == {
        "queue-down": "info"
    }  # normal when you index inline, so it must not turn the page amber
    assert health.overall(health.alerts(_rep(queue={"available": False}))) == "ok"


def test_pending_work_with_an_empty_queue_is_pointed_out():
    st = [
        {
            "key": "embeddings",
            "label": "Visual embeddings",
            "enabled": True,
            "pending": 1200,
            "hint": "photo-search index --queue",
        }
    ]
    got = health.alerts(_rep(stages=st))
    assert [(a["key"], a["level"]) for a in got] == [("idle-embeddings", "info")]
    assert "1,200" in got[0]["message"] and "photo-search index --queue" in got[0]["message"]
    busy = {
        "available": True,
        "queues": [{"name": "gpu", "queued": 3, "running": 0, "failed": 0, "workers": 1}],
    }
    assert _keys(_rep(stages=st, queue=busy)) == {}  # work is queued: nothing to say
    off = [{**st[0], "enabled": False}]
    assert _keys(_rep(stages=off)) == {}  # a stage that is switched off can't be "stuck"


def test_error_and_backup_alerts(settings):
    assert _keys(_rep(errors={"count": 7, "top": []})) == {"photo-errors": "warn"}
    assert _keys(_rep(backups={"dir": "/b", "exists": True, "count": 0, "newest": None})) == {
        "no-backup": "warn"
    }
    assert _keys(_rep(backups={"dir": "/b", "exists": False, "count": 0, "newest": None})) == {
        "no-backup": "warn"
    }
    old = {"dir": "/b", "exists": True, "count": 2, "newest": {"age_hours": 50.0}}
    got = health.alerts(_rep(backups=old))
    assert [a["key"] for a in got] == ["stale-backup"] and "2.1 days" in got[0]["message"]
    settings(backup_stale_hours="72")  # someone who backs up every few days can say so
    assert _keys(_rep(backups=old)) == {}


@pytest.mark.parametrize(
    ("total_gib", "free_gib", "expected"),
    [
        (100, 60, {}),                       # plenty
        (100, 8, {"disk-low": "warn"}),      # under 10% of a small disk
        (100, 4, {"disk-low": "warn"}),
        (100, 0.5, {"disk-full": "problem"}),
        (10, 6, {}),                         # a tiny disk is only worried below 5 GiB
        (10, 3, {"disk-low": "warn"}),
        (10, 0.5, {"disk-full": "problem"}),
        (4000, 400, {}),                     # 10% of 4 TB is 400 GB; that must not nag
        (4000, 60, {}),
        (4000, 45, {"disk-low": "warn"}),    # big disks warn under 50 GiB
        (4000, 12, {"disk-low": "warn"}),
        (4000, 8, {"disk-full": "problem"}), # and go red under 10 GiB
    ],
)  # fmt: skip
def test_disk_thresholds(total_gib, free_gib, expected):
    d = {
        "total": int(total_gib * 2**30),
        "free": int(free_gib * 2**30),
        "free_pct": round(100 * free_gib / total_gib, 1),
    }
    assert _keys(_rep(disk=d)) == expected


def test_a_failed_probe_is_a_warning_not_a_crash():
    got = health.alerts(
        _rep(stages={"error": "OperationalError: boom"}, backups={"error": "PermissionError: no"})
    )
    assert {a["key"] for a in got} == {"probe-stages", "probe-backups"} and all(
        a["level"] == "warn" for a in got
    )


def test_overall_takes_the_worst_level():
    mk = lambda *ls: [{"level": level, "key": "k", "message": "m"} for level in ls]  # noqa: E731
    assert health.overall(mk("info", "info")) == "ok"
    assert health.overall(mk("info", "warn")) == "warn"
    assert health.overall(mk("warn", "problem", "info")) == "problem"


# ------------------------------------------------------------------ whole report + API


def test_report_assembles_every_section(db, tmp_path, settings, monkeypatch):
    # pin the disk: the test data dir lives on /tmp, whose real free space would otherwise decide the status
    roomy = {
        "path": "/data",
        "total": 500 * 2**30,
        "used": 100 * 2**30,
        "free": 400 * 2**30,
        "free_pct": 80.0,
    }
    monkeypatch.setattr(health, "disk", lambda: roomy)
    d = tmp_path / "b"
    d.mkdir()
    settings(backups_dir=str(d))
    _dump(d, "photos-a.dump", 1)
    with get_conn() as conn:
        _embed(conn, _photo(conn, "a.jpg"))
        _photo(conn, "b.jpg")
        conn.commit()
    r = health.report(wait_for_disk=True, redis=fakeredis.FakeStrictRedis())
    assert {
        "stages",
        "errors",
        "database",
        "queue",
        "disk",
        "data",
        "backups",
        "alerts",
        "status",
        "generated_at",
    } <= set(r)
    assert r["status"] == "ok"  # the idle-queue note is informational
    assert [a["key"] for a in r["alerts"]] == ["idle-embeddings"]
    assert r["image_model"] == MODEL and r["data"]["computing"] is False


def test_one_broken_probe_leaves_the_rest_of_the_report_intact(db, monkeypatch):
    def boom():
        raise PermissionError("backups folder unreadable")

    monkeypatch.setattr(health, "backups", boom)
    r = health.report(wait_for_disk=True, redis=fakeredis.FakeStrictRedis())
    assert "PermissionError" in r["backups"]["error"]
    assert isinstance(r["stages"], list) and r["disk"]["total"] > 0
    assert "probe-backups" in {a["key"] for a in r["alerts"]} and r["status"] == "warn"


@pytest.fixture
def client(db, monkeypatch) -> TestClient:
    from api.main import create_app

    monkeypatch.setattr(
        health, "queue_status", lambda conn=None: {"available": False, "error": "ConnectionError"}
    )
    return TestClient(create_app())


def test_api_returns_json(client):
    r = client.get("/api/health/details")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "warn", "problem") and isinstance(body["stages"], list)
    assert any(s["key"] == "embeddings" for s in body["stages"])


def test_details_need_the_token_but_the_liveness_probe_does_not(db, settings, monkeypatch):
    from api.main import create_app

    monkeypatch.setattr(health, "queue_status", lambda conn=None: {"available": False})
    settings(auth_token="s3cret-token")
    c = TestClient(create_app())
    assert c.get("/api/health").status_code == 200  # Docker's healthcheck must keep working
    assert c.get("/api/health/details").status_code == 401  # it reveals paths and sizes
    ok = c.get("/api/health/details", headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 200
