from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import ValidationError

from api import geo
from api.config import get_settings
from api.db.session import get_conn
from api.routes.photos import thumb_url
from api.search.filters import BBox

router = APIRouter(tags=["map"])


@router.get("/map")
def info() -> dict[str, Any]:
    """Which basemap to draw, and how many photos have a location."""
    s = get_settings()
    if s.map_tile_url:
        basemap = {"kind": "tiles", "url": s.map_tile_url, "attribution": s.map_tile_attribution}
    elif s.basemap_path.is_file():
        basemap = {"kind": "pmtiles", "url": "/api/map/basemap.pmtiles", "attribution": ""}
    else:
        basemap = {"kind": "outline", "url": "", "attribution": ""}
    with get_conn() as conn:
        return {"basemap": basemap, **geo.summary(conn)}


@router.get("/map/basemap.pmtiles")
def basemap() -> FileResponse:
    """The local map file. The browser reads it in pieces with HTTP Range requests."""
    path = get_settings().basemap_path
    if not path.is_file():
        raise HTTPException(404, "no local basemap")
    return FileResponse(path, media_type="application/gzip")  # a type gzip leaves alone


@router.get("/map/clusters")
def clusters(
    west: float,
    south: float,
    east: float,
    north: float,
    zoom: Annotated[int, Query(ge=0, le=20)],
) -> list[dict[str, Any]]:
    try:
        bbox = BBox(west=west, south=south, east=east, north=north)
    except ValidationError as e:
        raise HTTPException(422, "invalid map bounds") from e
    with get_conn() as conn:
        rows = geo.clusters(conn, bbox, zoom)
    return [{**r, "thumb_url": thumb_url(r["photo_id"], r.pop("file_hash"))} for r in rows]
