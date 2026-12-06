"""Trash and restore: get rid of duplicates and burst rejects without ever losing a photo.

Trashing moves the file to DATA_DIR/trash and deletes its database rows (see migration
005). The order inside one photo's transaction is what makes it safe:

    copy to trash -> verify (size and hash) -> DB changes -> delete original -> commit

Any failure before the commit rolls the database back and removes the trash copy, and the
original is only deleted once everything else has succeeded. Nothing here ever hard-deletes
a photo's only copy; that is `purge`, which is CLI-only and asks first.

The original file is the only thing removed from the library folder. Sidecars (.xmp, .AAE)
stay where they are, so restoring a RAW puts it back next to its Lightroom keywords.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from api.config import get_settings
from api.db.session import Conn, get_conn
from api.paths import resolve, stored
from workers import media

log = logging.getLogger(__name__)

REASONS = ("duplicate", "burst", "manual")


class TrashError(Exception):
    """One photo couldn't be trashed or restored; nothing was changed for it."""


class GroupChanged(Exception):
    """The duplicate/burst group on screen is no longer the group in the database."""


def trash_root() -> Path:
    return get_settings().trash_dir


def _copy_verified(src: Path, dest: Path, size: int | None, file_hash: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    if size is not None and dest.stat().st_size != size:
        raise TrashError("copy was short; nothing was moved")
    if file_hash is not None and media.hash_file(dest, size) != file_hash:
        raise TrashError("copy does not match the original; nothing was moved")


# ---------------------------------------------------------------- trash


def _trash_one(
    conn: Conn, r: dict[str, Any], reason: str, keeper_id: uuid.UUID | None
) -> uuid.UUID:
    if r["media_type"] != "image" or r["is_video_frame"]:
        raise TrashError("only still photos can be trashed")
    src = Path(r["path"])
    if not src.exists():
        raise TrashError("the file is missing on disk")
    st = src.stat()
    if r["size_bytes"] is not None and st.st_size != r["size_bytes"]:
        raise TrashError("the file changed since it was indexed; run a scan first")

    tid = uuid.uuid4()
    dest = trash_root() / tid.hex[:2] / f"{tid}_{src.name}"
    thumb_src = resolve(r["thumb_path"])
    thumb_dest = trash_root() / "thumbs" / f"{tid}.jpg"
    original_gone = False
    try:
        # the hash check also catches a file edited in place since indexing
        _copy_verified(src, dest, st.st_size, r["file_hash"])
        has_thumb = False
        if thumb_src is not None and thumb_src.exists():
            thumb_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(thumb_src, thumb_dest)
            has_thumb = True
        conn.execute(
            "INSERT INTO trash (id, original_path, trash_path, thumb_path, file_hash, size_bytes, taken_at, "
            "width, height, reason, keeper_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                tid, str(src), stored(dest), stored(thumb_dest) if has_thumb else None, r["file_hash"],
                st.st_size, r["taken_at"], r["width"], r["height"], reason, keeper_id,
            ),
        )  # fmt: skip
        # A backup folder that still holds this photo must not re-import it. A row that
        # exists already (imported, duplicate) blocks that too; only an error row needs upgrading.
        conn.execute(
            "INSERT INTO imports (file_hash, source_path, dest_path, status) VALUES (%s,%s,%s,'trashed') "
            "ON CONFLICT (file_hash) DO UPDATE SET status = 'trashed' WHERE imports.status = 'error'",
            (r["file_hash"], str(src), stored(dest)),
        )
        conn.execute("DELETE FROM photos WHERE id = %s", (r["id"],))
        src.unlink()
        original_gone = True
        conn.commit()
    except BaseException:
        conn.rollback()
        if original_gone:
            # the commit failed after the original was deleted: the trash copy is now the only one
            log.critical("trashed copy is the ONLY copy of %s; it is at %s", src, dest)
        else:
            dest.unlink(missing_ok=True)
            thumb_dest.unlink(missing_ok=True)
        raise
    if thumb_src is not None:
        thumb_src.unlink(missing_ok=True)
    return tid


def prune_groups() -> None:
    """After photos leave, drop groups of one and give a group that lost its pick a new one."""
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM photo_groups g USING ("
            " SELECT kind, group_id FROM photo_groups GROUP BY kind, group_id HAVING count(*) < 2"
            ") s WHERE g.kind = s.kind AND g.group_id = s.group_id"
        )
        conn.execute(
            """
            UPDATE photo_groups g SET is_best = TRUE
            WHERE (g.kind, g.group_id, g.photo_id) IN (
                SELECT DISTINCT ON (a.kind, a.group_id) a.kind, a.group_id, a.photo_id
                FROM photo_groups a JOIN photos p ON p.id = a.photo_id
                WHERE NOT EXISTS (SELECT 1 FROM photo_groups b
                                  WHERE b.kind = a.kind AND b.group_id = a.group_id AND b.is_best)
                ORDER BY a.kind, a.group_id, p.sharpness DESC NULLS LAST, p.id
            )
            """
        )
        conn.commit()


def trash_photos(
    ids: list[uuid.UUID], reason: str = "manual", keeper_id: uuid.UUID | None = None
) -> dict[str, Any]:
    """Trash these photos. Each is its own transaction, so one bad file doesn't block the rest."""
    if reason not in REASONS:
        raise ValueError(f"reason must be one of {REASONS}")
    ids = list(dict.fromkeys(ids))
    if keeper_id is not None and keeper_id in ids:
        raise ValueError("the keeper cannot be in the set being trashed")
    trashed: list[uuid.UUID] = []
    trash_ids: list[uuid.UUID] = []
    failed: list[dict[str, str]] = []
    with get_conn() as conn:
        if (
            keeper_id is not None
            and not conn.execute("SELECT 1 FROM photos WHERE id = %s", (keeper_id,)).fetchone()
        ):
            raise ValueError("the keeper is not in the library")
        rows = {
            r["id"]: r
            for r in conn.execute(
                "SELECT id, path, file_hash, size_bytes, thumb_path, taken_at, width, height, media_type, "
                "is_video_frame FROM photos WHERE id = ANY(%s)",
                (ids,),
            )
        }
        for pid in ids:
            if pid not in rows:
                failed.append({"id": str(pid), "error": "not in the library"})
                continue
            try:
                trash_ids.append(_trash_one(conn, rows[pid], reason, keeper_id))
                trashed.append(pid)
            except (TrashError, OSError) as e:
                failed.append({"id": str(pid), "error": str(e) or type(e).__name__})
    if trashed:
        prune_groups()
    # trash_ids are what `restore` takes (the photo ids stop existing once trashed)
    return {
        "trashed": [str(t) for t in trashed],
        "trash_ids": [str(t) for t in trash_ids],
        "failed": failed,
    }


def keep_one(
    kind: str, group_id: int, keep: uuid.UUID, expected: list[uuid.UUID]
) -> dict[str, Any]:
    """Keep one member of a duplicate/burst group and trash the rest.

    `expected` is the membership the user was looking at. Group ids are renumbered whenever
    `organize` runs, so if the group in the database no longer matches, refuse rather than
    trash photos from a different group."""
    if kind not in ("duplicate", "burst"):
        raise ValueError("kind must be duplicate or burst")
    with get_conn() as conn:
        members = [
            r["photo_id"]
            for r in conn.execute(
                "SELECT photo_id FROM photo_groups WHERE kind = %s AND group_id = %s",
                (kind, group_id),
            )
        ]
    if set(members) != set(expected):
        raise GroupChanged("this group changed since you loaded it; reload and try again")
    if keep not in members:
        raise ValueError("the photo to keep is not in the group")
    return trash_photos([m for m in members if m != keep], reason=kind, keeper_id=keep)


# ---------------------------------------------------------------- list / restore / purge


def list_trash(limit: int = 100, offset: int = 0) -> dict[str, Any]:
    with get_conn() as conn:
        items = conn.execute(
            "SELECT id, original_path, reason, trashed_at, size_bytes, taken_at, width, height, keeper_id, "
            "thumb_path IS NOT NULL AS has_thumb FROM trash ORDER BY trashed_at DESC, id LIMIT %s OFFSET %s",
            (limit, offset),
        ).fetchall()
        tot = conn.execute(
            "SELECT count(*) AS n, coalesce(sum(size_bytes), 0) AS b FROM trash"
        ).fetchone()
    return {"items": items, "total": tot["n"] if tot else 0, "bytes": int(tot["b"]) if tot else 0}


def restore(ids: list[uuid.UUID], *, inline: bool = False) -> dict[str, Any]:
    """Move trashed photos back to where they were and index them again.

    Indexing is queued for the GPU worker (inline=False, what the API does) or run here
    (inline=True, the CLI). If neither is available the photos are back and searchable
    by metadata once `photo-search index` has run."""
    from workers.ingest import scan

    restored: list[Path] = []
    failed: list[dict[str, str]] = []
    with get_conn() as conn:
        rows = {r["id"]: r for r in conn.execute("SELECT * FROM trash WHERE id = ANY(%s)", (ids,))}
        for tid in dict.fromkeys(ids):
            r = rows.get(tid)
            if r is None:
                failed.append({"id": str(tid), "error": "not in the trash"})
                continue
            try:
                dest = _restore_one(conn, r)
                restored.append(dest)
            except (TrashError, OSError) as e:
                conn.rollback()
                failed.append({"id": str(tid), "error": str(e) or type(e).__name__})
    out: dict[str, Any] = {
        "restored": len(restored),
        "failed": failed,
        "indexed": 0,
        "queued": False,
    }
    if not restored:
        return out
    stats = scan(restored, remove_missing=False)
    ids_new = stats.photo_ids
    out["indexed"] = len(ids_new)
    if ids_new and inline:
        from workers.pipeline import run_pipeline

        run_pipeline(scan=False, ids=ids_new, faces=bool(get_settings().face_roots))
    elif ids_new:
        try:
            from workers.queue import enqueue_ids

            enqueue_ids(ids_new)
            out["queued"] = True
        except Exception:
            log.warning(
                "could not queue indexing for restored photos; run `photo-search index`",
                exc_info=True,
            )
    return out


def _restore_one(conn: Conn, r: dict[str, Any]) -> Path:
    src = resolve(r["trash_path"])
    dest = Path(r["original_path"])
    if src is None or not src.exists():
        raise TrashError("the trashed file is missing")
    if dest.exists():
        if media.hash_file(dest) != r["file_hash"]:
            raise TrashError(f"a different file is already at {dest}")
        # already back (an interrupted restore); just clean up the trash entry
    else:
        _copy_verified(src, dest, r["size_bytes"], r["file_hash"])
    conn.execute("DELETE FROM trash WHERE id = %s", (r["id"],))
    conn.execute(
        "DELETE FROM imports WHERE file_hash = %s AND status = 'trashed'", (r["file_hash"],)
    )
    conn.commit()
    src.unlink(missing_ok=True)
    if (t := resolve(r["thumb_path"])) is not None:
        t.unlink(missing_ok=True)
    return dest


def purge(older_than_days: float | None = None, *, dry_run: bool = False) -> dict[str, Any]:
    """Permanently delete trashed files. `older_than_days=None` means everything in the trash.
    The imports ledger keeps the hash, so a purged photo is not re-imported from a backup folder."""
    where = (
        "" if older_than_days is None else "WHERE trashed_at < now() - make_interval(secs => %s)"
    )
    params: tuple[Any, ...] = () if older_than_days is None else (older_than_days * 86400,)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT id, trash_path, thumb_path, size_bytes FROM trash {where}", params
        ).fetchall()
        n_bytes = sum(r["size_bytes"] or 0 for r in rows)
        if dry_run:
            return {"would_delete": len(rows), "bytes": n_bytes}
        for r in rows:
            for p in (resolve(r["trash_path"]), resolve(r["thumb_path"])):
                if p is not None:
                    p.unlink(missing_ok=True)
            conn.execute("DELETE FROM trash WHERE id = %s", (r["id"],))
        conn.commit()
    return {"deleted": len(rows), "bytes": n_bytes}
