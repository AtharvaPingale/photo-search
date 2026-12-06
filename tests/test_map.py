from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api import geo
from api.config import get_settings
from api.db.session import get_conn
from api.search.engine import SearchRequest, search
from api.search.filters import BBox, SearchFilters
from tests.conftest import make_photo
from workers.embed import embed_pending
from workers.ingest import scan

WORLD = BBox(west=-180, south=-90, east=180, north=90)
PARIS = BBox(west=2.0, south=48.5, east=2.7, north=49.2)


@pytest.fixture
def api(db):
    from api.main import create_app

    return TestClient(create_app())


@pytest.fixture
def settings(monkeypatch):
    """Pin the map settings, whatever the developer's .env says."""

    def apply(**kw: str):
        for k, v in kw.items():
            monkeypatch.setenv(f"PS_{k.upper()}", v)
        get_settings.cache_clear()
        return get_settings()

    apply(map_tile_url="", map_tile_attribution="")
    yield apply
    monkeypatch.undo()
    get_settings.cache_clear()


@pytest.fixture()
def places(db, tmp_path):
    """Two photos in Paris, one in Sydney, two either side of the antimeridian, one with no GPS."""
    spots = {
        "paris1": (48.8566, 2.3522, (200, 30, 30)),
        "paris2": (48.8570, 2.3530, (30, 30, 200)),
        "sydney": (-33.8688, 151.2093, (30, 200, 30)),
        "fiji_e": (-17.0, 179.5, (200, 200, 30)),
        "fiji_w": (-17.0, -179.5, (30, 200, 200)),
        "nowhere": (None, None, (120, 120, 120)),
    }
    for name, (_, _, colour) in spots.items():
        make_photo(tmp_path / f"{name}.jpg", colour)
    scan([tmp_path])
    embed_pending()
    with get_conn() as conn:
        for name, (lat, lon, _) in spots.items():
            conn.execute(
                "UPDATE photos SET lat = %s, lon = %s, place_name = %s WHERE path LIKE %s",
                (lat, lon, name.rstrip("12"), f"%/{name}.jpg"),
            )
        conn.commit()


def _clusters(bbox: BBox, zoom: int):
    with get_conn() as conn:
        return geo.clusters(conn, bbox, zoom)


def test_bbox_validation():
    with pytest.raises(ValidationError):
        BBox(west=0, south=10, east=1, north=5)
    with pytest.raises(ValidationError):
        BBox(west=-181, south=0, east=1, north=5)


def test_world_zoom_groups_neighbours_and_skips_unlocated(places):
    rows = _clusters(WORLD, 2)
    assert sum(r["n"] for r in rows) == 5
    assert rows[0]["n"] == 2 and rows[0]["place_name"] == "paris"
    assert rows[0]["south"] == 48.8566 and rows[0]["east"] == 2.3530


def test_zooming_in_splits_a_cluster(places):
    assert [r["n"] for r in _clusters(PARIS, 8)] == [2]
    assert [r["n"] for r in _clusters(PARIS, 20)] == [1, 1]


def test_view_across_the_antimeridian(places):
    rows = _clusters(BBox(west=170, south=-30, east=-170, north=0), 5)
    assert sorted(r["place_name"] for r in rows) == ["fiji_e", "fiji_w"]


def test_a_clusters_own_bounds_select_exactly_its_photos(places, api):
    for c in api.get("/api/map/clusters", params={**WORLD.model_dump(), "zoom": 3}).json():
        box = {k: c[k] for k in ("west", "south", "east", "north")}
        assert len(api.post("/api/photos/browse", json={"bbox": box}).json()) == c["n"]


def test_search_inside_an_area(places):
    r = search(SearchRequest(q="red", parse="off", filters=SearchFilters(bbox=PARIS)))
    assert sorted(h.path.rsplit("/", 1)[-1] for h in r.hits) == ["paris1.jpg", "paris2.jpg"]


def test_fallback_never_leaves_the_area(places):
    empty_sea = BBox(west=-40, south=0, east=-30, north=10)
    r = search(SearchRequest(q="red", parse="off", filters=SearchFilters(bbox=empty_sea)))
    assert r.hits == [] and not r.fallback_used
    # other filters matching nothing are still dropped, the area is not
    r = search(SearchRequest(q="red", parse="off", filters=SearchFilters(bbox=PARIS, camera="zzz")))
    assert r.fallback_used and len(r.hits) == 2


def test_info_and_summary(places, settings, api):
    r = api.get("/api/map").json()
    assert (r["located"], r["unlocated"]) == (5, 1)
    assert r["bounds"]["south"] == -33.8688
    assert r["basemap"]["kind"] == "outline"


def test_empty_library(db):
    with get_conn() as conn:
        assert geo.summary(conn) == {"located": 0, "unlocated": 0, "bounds": None}


def test_local_basemap_serves_ranges_uncompressed(db, settings, api):
    s = settings()
    s.basemap_path.parent.mkdir(parents=True, exist_ok=True)
    s.basemap_path.write_bytes(bytes(range(256)) * 20)
    try:
        assert api.get("/api/map").json()["basemap"]["kind"] == "pmtiles"
        r = api.get(
            "/api/map/basemap.pmtiles",
            headers={"Range": "bytes=256-2303", "Accept-Encoding": "gzip"},
        )
        assert r.status_code == 206 and "content-encoding" not in r.headers
        assert r.content == bytes(range(256)) * 8
    finally:
        s.basemap_path.unlink()
    assert api.get("/api/map/basemap.pmtiles").status_code == 404


def test_online_tiles_only_when_configured(db, settings, api):
    settings(map_tile_url="https://tiles.example/{z}/{x}/{y}.png")
    assert api.get("/api/map").json()["basemap"]["kind"] == "tiles"


def test_bad_bounds_are_a_422(db, api):
    p = {"west": 0, "south": 50, "east": 1, "north": 10, "zoom": 3}
    assert api.get("/api/map/clusters", params=p).status_code == 422
