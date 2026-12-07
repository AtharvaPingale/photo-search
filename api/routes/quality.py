"""Labelling "which is the best shot?" in bursts, the training data for workers.quality."""

from __future__ import annotations

import json
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from api.db.session import get_conn
from api.urls import display_url, thumb_url
from workers import quality

router = APIRouter(prefix="/quality", tags=["quality"])

MAX_GROUP = 12


class LabelIn(BaseModel):
    best: uuid.UUID
    photo_ids: list[uuid.UUID] = Field(min_length=2, max_length=MAX_GROUP)


def _count(conn: Any, sql: str) -> int:
    row = conn.execute(sql).fetchone()
    return int(row["n"]) if row else 0


@router.get("/next")
def next_groups(n: Annotated[int, Query(ge=1, le=20)] = 5) -> list[dict[str, Any]]:
    """Random unlabelled bursts (random, not largest-first, so the labelled sample isn't biased)."""
    with get_conn() as conn:
        gids = [
            r["group_id"]
            for r in conn.execute(
                """
                SELECT g.group_id FROM photo_groups g
                WHERE g.kind = 'burst'
                GROUP BY g.group_id
                HAVING count(*) BETWEEN 2 AND %(mx)s
                   AND NOT bool_or(EXISTS (SELECT 1 FROM quality_labels q WHERE q.photo_id = g.photo_id))
                ORDER BY random() LIMIT %(n)s
                """,
                {"mx": MAX_GROUP, "n": n},
            )
        ]
        rows = conn.execute(
            "SELECT g.group_id, g.photo_id, p.file_hash FROM photo_groups g JOIN photos p ON p.id = g.photo_id "
            "WHERE g.kind = 'burst' AND g.group_id = ANY(%s) ORDER BY g.group_id, p.taken_at, p.id",
            (gids,),
        ).fetchall()
    out: dict[int, dict[str, Any]] = {}
    for r in rows:
        grp = out.setdefault(r["group_id"], {"group_id": r["group_id"], "photos": []})
        grp["photos"].append(
            {
                "photo_id": r["photo_id"],
                "thumb_url": thumb_url(r["photo_id"], r["file_hash"], size=512),
                "display_url": display_url(r["photo_id"], r["file_hash"]),
            }
        )
    return [out[g] for g in gids if g in out]


@router.post("/labels")
def add_label(body: LabelIn) -> dict[str, Any]:
    ids = list(dict.fromkeys(body.photo_ids))
    if body.best not in ids or len(ids) < 2:
        raise HTTPException(422, "best must be one of at least two distinct photo_ids")
    with get_conn() as conn:
        known = conn.execute("SELECT id FROM photos WHERE id = ANY(%s)", (ids,)).fetchall()
        if len(known) != len(ids):
            raise HTTPException(404, "unknown photo id")
        if conn.execute(
            "SELECT 1 FROM quality_labels WHERE photo_id = ANY(%s) LIMIT 1", (ids,)
        ).fetchone():
            raise HTTPException(409, "already labelled; undo that label first")
        label_set = uuid.uuid4()
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO quality_labels (label_set, photo_id, is_best) VALUES (%s, %s, %s)",
                [(label_set, p, p == body.best) for p in ids],
            )
        conn.commit()
    return {"label_set": label_set}


@router.delete("/labels/{label_set}")
def undo_label(label_set: uuid.UUID) -> dict[str, bool]:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM quality_labels WHERE label_set = %s", (label_set,))
        conn.commit()
    return {"deleted": cur.rowcount > 0}


@router.get("/stats")
def stats() -> dict[str, Any]:
    with get_conn() as conn:
        labelled = _count(
            conn,
            # only sets training can use: every member still there, or saved when trashed
            "SELECT count(*) AS n FROM (SELECT q.label_set FROM quality_labels q "
            "LEFT JOIN photos p ON p.id = q.photo_id GROUP BY q.label_set "
            "HAVING count(*) > 1 AND bool_and(p.id IS NOT NULL OR q.sharpness IS NOT NULL)) s",
        )
        scored = _count(conn, "SELECT count(*) AS n FROM photos WHERE quality IS NOT NULL")
    head = None
    if quality.head_path().exists():
        d = json.loads(quality.head_path().read_text())
        head = {k: d[k] for k in ("model", "use_embedding", "n_sets", "cv_top1", "trained_at")}
    return {
        "labelled_sets": labelled,
        "needed": quality.MIN_SETS_TO_TRAIN,
        "scored_photos": scored,
        "head": head,
    }
