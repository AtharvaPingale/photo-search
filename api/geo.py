"""Photo clusters for the map view: a grid in Web Mercator, the projection the map draws."""

from __future__ import annotations

from typing import Any

from api.db.session import Conn
from api.search.filters import BBox

CELLS_PER_TILE = 4  # a 256 px map tile -> 64 px cells
MAX_CLUSTERS = 1000
MERCATOR_LIMIT = 85.0511  # Web Mercator is undefined at the poles

# what the map counts: the same rows /photos/browse returns, so a cluster's count
# and the grid it opens agree
PHOTOS = "p.media_type = 'image' AND NOT p.is_video_frame"  # a video is not 60 photos
LOCATED = f"{PHOTOS} AND p.lat IS NOT NULL AND p.lon IS NOT NULL"


def clusters(conn: Conn, bbox: BBox, zoom: int) -> list[dict[str, Any]]:
    where, params = bbox.to_sql("p")
    return conn.execute(
        f"""
        WITH pts AS (
          SELECT p.id, p.file_hash, p.lat, p.lon, p.place_name, p.taken_at,
                 radians(greatest(-{MERCATOR_LIMIT}, least({MERCATOR_LIMIT}, p.lat))) AS phi
          FROM photos p WHERE {LOCATED} AND {where}
        )
        SELECT count(*) AS n, avg(lat) AS lat, avg(lon) AS lon,
               min(lat) AS south, max(lat) AS north, min(lon) AS west, max(lon) AS east,
               mode() WITHIN GROUP (ORDER BY place_name) AS place_name,
               (array_agg(id ORDER BY taken_at DESC NULLS LAST, id))[1] AS photo_id,
               (array_agg(file_hash ORDER BY taken_at DESC NULLS LAST, id))[1] AS file_hash
        FROM pts
        GROUP BY floor((lon + 180) / 360 * %(cells)s),
                 floor((1 - ln(tan(phi) + 1 / cos(phi)) / pi()) / 2 * %(cells)s)
        ORDER BY n DESC, photo_id
        LIMIT %(limit)s
        """,
        {**params, "cells": CELLS_PER_TILE * 2**zoom, "limit": MAX_CLUSTERS},
    ).fetchall()


def summary(conn: Conn) -> dict[str, Any]:
    """How much of the library is on the map, and where to point it first."""
    row = conn.execute(
        f"""
        SELECT count(*) FILTER (WHERE {LOCATED}) AS located,
               count(*) FILTER (WHERE {PHOTOS} AND (p.lat IS NULL OR p.lon IS NULL)) AS unlocated,
               min(p.lat) FILTER (WHERE {LOCATED}) AS south, max(p.lat) FILTER (WHERE {LOCATED}) AS north,
               min(p.lon) FILTER (WHERE {LOCATED}) AS west, max(p.lon) FILTER (WHERE {LOCATED}) AS east
        FROM photos p
        """
    ).fetchone()
    assert row is not None  # an aggregate always returns a row
    bounds = {k: row.pop(k) for k in ("west", "south", "east", "north")}
    return {**row, "bounds": bounds if row["located"] else None}
