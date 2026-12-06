"""System health: how far indexing has got, whether the queue is moving, disk, backups, errors.

Every probe is independent and fails soft: a Redis that isn't running (normal when you index
inline) or an unreadable folder shows up as that section's own error, never as a broken page.
`alerts()` turns the raw numbers into the short list a person should act on, and is a pure
function of the report so its rules are easy to test.

"Pending" uses the same predicates as the workers that do the work (embed.PENDING_SQL,
caption_pending, ocr_pending, detect_pending), otherwise this page would disagree with what
`photo-search index` is about to do.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from api.config import get_settings
from api.db.session import Conn, get_conn
from api.ml.registry import get_image_model_spec

log = logging.getLogger(__name__)

GIB = 2**30


def disk_thresholds(total: int) -> tuple[float, float]:
    """(warn_below, problem_below) free bytes. Percentages only matter on small disks: 10% of a
    4 TB drive is 400 GB, far more headroom than a photo index needs, so big disks are capped at
    50 GiB / 10 GiB, and tiny ones never go below 5 GiB / 1 GiB."""
    return max(5 * GIB, min(0.10 * total, 50 * GIB)), max(1 * GIB, min(0.02 * total, 10 * GIB))


USAGE_TTL_S = 600.0

# photos the model stages can work on (matches embed.PENDING_SQL)
INDEXABLE = "p.media_type = 'image' AND p.thumb_path IS NOT NULL AND p.error IS NULL"


def _safe(fn: Any) -> Any:
    try:
        return fn()
    except Exception as e:
        log.warning("health probe failed: %s", e, exc_info=True)
        return {"error": f"{type(e).__name__}: {e}"}


def _n(conn: Conn, sql: str, params: dict[str, Any] | None = None) -> int:
    row = conn.execute(sql, params or {}).fetchone()
    return int(row["n"]) if row else 0


# ------------------------------------------------------------------ indexing stages


def _stage(
    key: str, label: str, enabled: bool, total: int, pending: int, hint: str = ""
) -> dict[str, Any]:
    done = max(0, total - pending)
    return {
        "key": key,
        "label": label,
        "enabled": enabled,
        "total": total,
        "done": done,
        "pending": pending,
        "pct": round(100.0 * done / total, 1) if total else 100.0,
        "hint": hint,
    }


def stages(conn: Conn) -> list[dict[str, Any]]:
    from workers import quality
    from workers.caption import configured_caption_name

    s = get_settings()
    model = get_image_model_spec().name
    out: list[dict[str, Any]] = []

    base = "FROM photos p WHERE NOT p.is_video_frame AND p.error IS NULL"
    out.append(
        _stage(
            "thumbnails",
            "Thumbnails",
            True,
            _n(conn, f"SELECT count(*) AS n {base}"),
            _n(conn, f"SELECT count(*) AS n {base} AND p.thumb_path IS NULL"),
            "photo-search repair",
        )
    )

    total = _n(conn, f"SELECT count(*) AS n FROM photos p WHERE {INDEXABLE}")
    no_emb = _n(
        conn,
        f"SELECT count(*) AS n FROM photos p WHERE {INDEXABLE} AND NOT EXISTS "
        "(SELECT 1 FROM image_embeddings e WHERE e.photo_id = p.id AND e.model = %(m)s)",
        {"m": model},
    )
    out.append(
        _stage("embeddings", "Visual embeddings", True, total, no_emb, "photo-search index --queue")
    )

    cap = configured_caption_name()
    if cap is None:
        out.append(_stage("captions", "Captions", False, 0, 0))
    else:
        pending = _n(
            conn,
            f"SELECT count(*) AS n FROM photos p WHERE {INDEXABLE} AND NOT EXISTS "
            "(SELECT 1 FROM captions c WHERE c.photo_id = p.id AND c.model = %(m)s)",
            {"m": cap},
        )
        out.append(
            _stage("captions", "Captions", True, total, pending, "photo-search index --queue")
        )

    if s.ocr_backend == "none":
        out.append(_stage("ocr", "Text in photos (OCR)", False, 0, 0))
    else:
        # ocr_pending works on photos that already have an embedding (its gate reads it)
        with_emb = _n(
            conn,
            "SELECT count(*) AS n FROM photos p JOIN image_embeddings e ON e.photo_id = p.id AND e.model = %(m)s",
            {"m": model},
        )
        pending = _n(
            conn,
            "SELECT count(*) AS n FROM photos p JOIN image_embeddings e ON e.photo_id = p.id AND e.model = %(m)s "
            "WHERE NOT EXISTS (SELECT 1 FROM ocr_text o WHERE o.photo_id = p.id)",
            {"m": model},
        )
        out.append(
            _stage(
                "ocr", "Text in photos (OCR)", True, with_emb, pending, "photo-search index --queue"
            )
        )

    if not s.face_roots:
        out.append(_stage("faces", "Faces (opt-in folders)", False, 0, 0))
    else:
        from workers.faces import _opted_in_sql

        opted, params = _opted_in_sql(s.face_roots)
        scope = f"FROM photos p WHERE p.media_type = 'image' AND p.error IS NULL AND {opted}"
        out.append(
            _stage(
                "faces",
                "Faces (opt-in folders)",
                True,
                _n(conn, f"SELECT count(*) AS n {scope}", params),
                _n(conn, f"SELECT count(*) AS n {scope} AND p.faces_indexed_at IS NULL", params),
                "photo-search faces detect",
            )
        )

    if not s.video_enabled:
        out.append(_stage("video", "Video frames", False, 0, 0))
    else:
        out.append(
            _stage(
                "video",
                "Video frames",
                True,
                _n(conn, "SELECT count(*) AS n FROM photos WHERE media_type = 'video'"),
                _n(
                    conn,
                    "SELECT count(*) AS n FROM photos WHERE media_type = 'video' AND frames_indexed_at IS NULL",
                ),
                "photo-search index",
            )
        )

    head = quality.load_head()
    if head is None:
        out.append(
            _stage(
                "quality",
                "Quality scores",
                False,
                0,
                0,
                "label bursts, then photo-search quality train",
            )
        )
    else:
        scope = (
            "FROM photos p JOIN image_embeddings e ON e.photo_id = p.id AND e.model = %(m)s "
            "WHERE p.sharpness IS NOT NULL AND p.exposure_clip IS NOT NULL"
        )
        out.append(
            _stage(
                "quality",
                "Quality scores",
                True,
                _n(conn, f"SELECT count(*) AS n {scope}", {"m": head.model}),
                _n(
                    conn,
                    f"SELECT count(*) AS n {scope} AND (p.quality IS NULL OR p.quality_model IS DISTINCT FROM %(m)s)",
                    {"m": head.model},
                ),
                "photo-search quality score",
            )
        )
    return out


# ------------------------------------------------------------------ failures


def errors(conn: Conn) -> dict[str, Any]:
    """Photos the indexer could not read. They are left out of every stage total above."""
    top = conn.execute(
        "SELECT left(error, 120) AS error, count(*) AS n FROM photos WHERE error IS NOT NULL "
        "GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5"
    ).fetchall()
    return {
        "count": _n(conn, "SELECT count(*) AS n FROM photos WHERE error IS NOT NULL"),
        "top": top,
    }


# ------------------------------------------------------------------ job queue


_QUEUE_RETRY_S = 30.0
_queue_down: tuple[float, dict[str, Any]] | None = None


def queue_status(conn: Any = None) -> dict[str, Any]:
    """Depth of each RQ queue, jobs running and failed, and how many workers are listening.

    `conn` is injectable for tests. Two things keep an absent Redis from making the page slow:
    short timeouts (an unreachable host would otherwise hang it), and remembering a failure for
    _QUEUE_RETRY_S seconds, because running without Redis (inline indexing) is a normal setup and
    the page polls every few seconds."""
    global _queue_down
    own = conn is None
    if own and _queue_down and time.time() - _queue_down[0] < _QUEUE_RETRY_S:
        return _queue_down[1]
    try:
        from redis import Redis
        from rq import Queue, Worker

        conn = conn or Redis.from_url(
            get_settings().redis_url, socket_connect_timeout=1, socket_timeout=2
        )
        conn.ping()
        out: dict[str, Any] = {"available": True, "queues": []}
        for name in ("ingest", "gpu"):
            q = Queue(name, connection=conn)
            out["queues"].append(
                {
                    "name": name,
                    "queued": q.count,
                    "running": q.started_job_registry.count,
                    "failed": q.failed_job_registry.count,
                    "workers": Worker.count(queue=q),
                }
            )
        if own:
            _queue_down = None
        return out
    except Exception as e:
        down = {"available": False, "error": type(e).__name__}
        if own:
            _queue_down = (time.time(), down)
        return down


# ------------------------------------------------------------------ storage


def disk() -> dict[str, Any]:
    d = get_settings().data_dir
    d.mkdir(parents=True, exist_ok=True)
    u = shutil.disk_usage(d)
    return {
        "path": str(d),
        "total": u.total,
        "used": u.used,
        "free": u.free,
        "free_pct": round(100 * u.free / u.total, 1),
    }


def database(conn: Conn) -> dict[str, Any]:
    size = conn.execute("SELECT pg_database_size(current_database()) AS n").fetchone()
    tables = conn.execute(
        "SELECT c.relname AS name, pg_total_relation_size(c.oid) AS bytes FROM pg_class c "
        "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'public' AND c.relkind = 'r' "
        "ORDER BY 2 DESC LIMIT 5"
    ).fetchall()
    return {"bytes": int(size["n"]) if size else 0, "tables": tables}


def dir_sizes(root: Path) -> dict[str, int]:
    """Bytes per top-level folder of `root` (loose files under '(files)'). Symlinks are not followed."""
    sizes: dict[str, int] = {}
    if not root.exists():
        return sizes
    with os.scandir(root) as top:
        for entry in top:
            if entry.is_symlink():
                continue
            name = entry.name if entry.is_dir(follow_symlinks=False) else "(files)"
            total = 0
            stack = [entry.path]
            while stack:
                p = stack.pop()
                try:
                    with os.scandir(p) as it:
                        for e in it:
                            if e.is_symlink():
                                continue
                            if e.is_dir(follow_symlinks=False):
                                stack.append(e.path)
                            else:
                                total += e.stat(follow_symlinks=False).st_size
                except NotADirectoryError:
                    total += os.stat(p, follow_symlinks=False).st_size
                except OSError:
                    continue
            sizes[name] = sizes.get(name, 0) + total
    return sizes


_usage_lock = threading.Lock()
_usage_cache: dict[str, tuple[float, dict[str, int]]] = {}
_usage_busy: set[str] = set()


def _measure(root: Path) -> None:
    try:
        sizes = dir_sizes(root)
        with _usage_lock:
            _usage_cache[str(root)] = (time.time(), sizes)
    finally:
        with _usage_lock:
            _usage_busy.discard(str(root))


def data_usage(root: Path, *, wait: bool = False, ttl_s: float = USAGE_TTL_S) -> dict[str, Any]:
    """Folder sizes under the data dir. Walking 100k thumbnails takes seconds, so the answer is
    cached and refreshed in the background; the page shows the last measurement meanwhile.
    `wait=True` measures inline (tests, the CLI)."""
    key = str(root)
    with _usage_lock:
        hit = _usage_cache.get(key)
        fresh = hit is not None and time.time() - hit[0] < ttl_s
        start = not fresh and not wait and key not in _usage_busy
        if start:
            _usage_busy.add(key)
    if wait and not fresh:
        _measure(root)
        with _usage_lock:
            hit = _usage_cache[key]
    elif start:
        threading.Thread(target=_measure, args=(root,), daemon=True).start()
    if hit is None:
        return {"computing": True, "dirs": {}, "total": 0}
    return {
        "computing": not fresh and not wait,
        "dirs": hit[1],
        "total": sum(hit[1].values()),
        "computed_at": datetime.fromtimestamp(hit[0], UTC).isoformat(),
    }


# ------------------------------------------------------------------ backups


def backups() -> dict[str, Any]:
    from api.db.backup import list_backups

    d = get_settings().backups_dir
    if not d.exists():
        return {"dir": str(d), "exists": False, "count": 0, "newest": None, "total_mb": 0.0}
    found = list_backups(d)  # newest first
    newest = None
    if found:
        path, mb, mtime = found[0]
        newest = {
            "name": path.name,
            "mb": round(mb, 1),
            "at": datetime.fromtimestamp(mtime, UTC).isoformat(),
            "age_hours": round((time.time() - mtime) / 3600, 1),
        }
    return {
        "dir": str(d),
        "exists": True,
        "count": len(found),
        "newest": newest,
        "total_mb": round(sum(mb for _, mb, _ in found), 1),
    }


# ------------------------------------------------------------------ what to act on


def alerts(rep: dict[str, Any]) -> list[dict[str, str]]:
    """The short list. 'problem' and 'warn' change the page's overall status; 'info' does not."""
    out: list[dict[str, str]] = []

    def add(level: str, key: str, message: str) -> None:
        out.append({"level": level, "key": key, "message": message})

    for name in ("stages", "errors", "database", "disk", "data", "backups"):
        v = rep.get(name)
        if isinstance(v, dict) and "error" in v:
            add("warn", f"probe-{name}", f"Could not read {name}: {v['error']}")

    q = rep.get("queue") or {}
    if not q.get("available"):
        add(
            "info",
            "queue-down",
            "The job queue (Redis) isn't reachable. That's fine if you index with `photo-search index`; "
            "the watcher and workers need it.",
        )
    else:
        for qq in q["queues"]:
            if qq["queued"] and not qq["workers"]:
                add(
                    "problem",
                    f"no-worker-{qq['name']}",
                    f"{qq['queued']} jobs are waiting on the {qq['name']} queue but no worker is running.",
                )
            if qq["failed"]:
                add(
                    "warn",
                    f"failed-{qq['name']}",
                    f"{qq['failed']} failed jobs on the {qq['name']} queue (see the worker log).",
                )

    st = rep.get("stages")
    if isinstance(st, list) and q.get("available"):
        busy = sum(qq["queued"] + qq["running"] for qq in q["queues"])
        if not busy:
            for s in st:
                if (
                    s["enabled"]
                    and s["pending"]
                    and s["key"] in ("embeddings", "captions", "ocr", "faces")
                ):
                    add(
                        "info",
                        f"idle-{s['key']}",
                        f"{s['pending']:,} photos still need {s['label'].lower()} and nothing is queued. Run `{s['hint']}`.",
                    )

    e = rep.get("errors")
    if isinstance(e, dict) and e.get("count"):
        add(
            "warn",
            "photo-errors",
            f"{e['count']:,} {'photo' if e['count'] == 1 else 'photos'} couldn't be read and "
            f"{'is' if e['count'] == 1 else 'are'} left out of search.",
        )

    b = rep.get("backups")
    if isinstance(b, dict) and "error" not in b:
        stale_h = get_settings().backup_stale_hours
        if not b["count"]:
            add(
                "warn",
                "no-backup",
                f"No backups found in {b['dir']}. Embeddings and face names took hours to make; `make backup`.",
            )
        elif b["newest"]["age_hours"] > stale_h:
            add(
                "warn",
                "stale-backup",
                f"The newest backup is {b['newest']['age_hours'] / 24:.1f} days old.",
            )

    d = rep.get("disk")
    if isinstance(d, dict) and "error" not in d:
        gib = d["free"] / GIB
        warn_below, bad_below = disk_thresholds(d["total"])
        if d["free"] < bad_below:
            add("problem", "disk-full", f"Only {gib:.1f} GiB free on the data disk.")
        elif d["free"] < warn_below:
            add("warn", "disk-low", f"Only {gib:.1f} GiB free on the data disk ({d['free_pct']}%).")
    return out


def overall(items: list[dict[str, str]]) -> str:
    levels = {a["level"] for a in items}
    return "problem" if "problem" in levels else "warn" if "warn" in levels else "ok"


def report(*, wait_for_disk: bool = False, redis: Any = None) -> dict[str, Any]:
    with get_conn() as conn:

        def probe(fn: Any) -> Any:
            def run() -> Any:
                with conn.transaction():  # a failed query must not poison the next probe
                    return fn(conn)

            return _safe(run)

        rep: dict[str, Any] = {
            "generated_at": datetime.now(UTC).isoformat(),
            "image_model": get_image_model_spec().name,
            "stages": probe(stages),
            "errors": probe(errors),
            "database": probe(database),
        }
    rep["queue"] = queue_status(redis)
    rep["disk"] = _safe(disk)
    rep["data"] = _safe(lambda: data_usage(get_settings().data_dir, wait=wait_for_disk))
    rep["backups"] = _safe(backups)
    items = alerts(rep)
    rep["alerts"] = items
    rep["status"] = overall(items)
    return rep
