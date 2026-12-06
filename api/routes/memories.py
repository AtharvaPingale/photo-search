from __future__ import annotations

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Query

from api import memories as mem
from api.db.session import get_conn

router = APIRouter(tags=["memories"])


@router.get("/memories")
def memories(
    on: Annotated[
        date | None, Query(description="the viewer's local date; default: the server's")
    ] = None,
    window: Annotated[int, Query(ge=0, le=14)] = 3,
    per_year: Annotated[int, Query(ge=1, le=60)] = 12,
) -> dict[str, Any]:
    """Photos and trips from around this date in earlier years."""
    with get_conn() as conn:
        return mem.memories(conn, on or date.today(), window=window, per_year=per_year)
