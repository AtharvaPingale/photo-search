from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from api import health

router = APIRouter(tags=["health"])


@router.get("/health/details")
def details() -> dict[str, Any]:
    """Indexing progress, queue depth, disk, backups and errors. Needs the token (unlike /health,
    which is a bare liveness probe), because it reveals folder paths and sizes."""
    return health.report()
