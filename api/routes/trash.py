"""Trash: list, restore, and the "keep one, trash the rest" action for duplicate/burst groups."""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api.db.session import get_conn
from api.paths import resolve
from workers import cleanup

router = APIRouter(tags=["trash"])


class TrashIn(BaseModel):
    photo_ids: list[uuid.UUID] = Field(min_length=1, max_length=500)


class RestoreIn(BaseModel):
    ids: list[uuid.UUID] = Field(min_length=1, max_length=500)


class KeepIn(BaseModel):
    keep: uuid.UUID
    photo_ids: list[uuid.UUID] = Field(
        min_length=2, max_length=500, description="the group as the user saw it"
    )


@router.get("/trash")
def list_trash(
    limit: Annotated[int, Query(ge=1, le=500)] = 200, offset: Annotated[int, Query(ge=0)] = 0
) -> dict[str, Any]:
    out = cleanup.list_trash(limit, offset)
    for it in out["items"]:
        it["thumb_url"] = f"/api/trash/{it['id']}/thumb" if it.pop("has_thumb") else None
    return out


@router.get("/trash/{trash_id}/thumb", response_model=None)
def trash_thumb(trash_id: uuid.UUID) -> FileResponse:
    with get_conn() as conn:
        row = conn.execute("SELECT thumb_path FROM trash WHERE id = %s", (trash_id,)).fetchone()
    p = resolve(row["thumb_path"]) if row else None
    if p is None or not p.exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(
        p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
    )


@router.post("/trash")
def trash(body: TrashIn) -> dict[str, Any]:
    """Trash specific photos (reason 'manual'). Groups use /groups/{kind}/{id}/keep instead."""
    return cleanup.trash_photos(body.photo_ids, reason="manual")


@router.post("/trash/restore")
def restore(body: RestoreIn) -> dict[str, Any]:
    return cleanup.restore(body.ids)


@router.post("/groups/{kind}/{group_id}/keep")
def keep(kind: Literal["duplicate", "burst"], group_id: int, body: KeepIn) -> dict[str, Any]:
    try:
        return cleanup.keep_one(kind, group_id, body.keep, body.photo_ids)
    except cleanup.GroupChanged as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
