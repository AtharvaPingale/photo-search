"""On this day: date-window maths, what gets collapsed or filtered, and the API."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient

from api import memories as mem
from api.db.session import get_conn


def _photo(conn, when: str, *, place: str | None = None, sharp: float = 100.0, clip: float | None = 0.0,
           media: str = "image", frame: bool = False) -> uuid.UUID:  # fmt: skip
    pid = uuid.uuid4()
    conn.execute(
        "INSERT INTO photos (id, path, file_hash, taken_at, place_name, sharpness, exposure_clip, media_type, "
        "is_video_frame) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (pid, f"/x/{pid}.jpg", uuid.uuid4().hex, datetime.fromisoformat(when).replace(tzinfo=UTC), place, sharp, clip, media, frame),
    )  # fmt: skip
    return pid


def _years(today: str, **kw):
    with get_conn() as conn:
        return mem.memories(conn, date.fromisoformat(today), **kw)


def test_window_and_years(db):
    with get_conn() as conn:
        for d in ("2025-12-05", "2025-12-06", "2025-12-09"):  # inside +-3 days of Dec 6, 1 year ago
            _photo(conn, f"{d}T10:00:00")
        for d in ("2023-12-03", "2023-12-04", "2023-12-08"):  # 3 years ago, edges of the window
            _photo(conn, f"{d}T10:00:00")
        for d in ("2024-12-10", "2024-12-11", "2024-11-30"):  # just outside (4 and 5 days, and 6)
            _photo(conn, f"{d}T10:00:00")
        for d in ("2026-12-05", "2026-12-06", "2026-12-07"):  # this year is not a memory
            _photo(conn, f"{d}T10:00:00")
        conn.commit()
    out = _years("2026-12-06")
    assert [(y["year"], y["years_ago"], y["n_photos"]) for y in out["years"]] == [
        (2025, 1, 3),
        (2023, 3, 3),
    ]


def test_window_wraps_new_year(db):
    with get_conn() as conn:
        for d in ("2024-12-30", "2025-01-01", "2025-01-04"):
            _photo(conn, f"{d}T09:00:00")
        _photo(conn, "2024-12-28T09:00:00")  # four days before Jan 2: outside
        conn.commit()
    out = _years("2026-01-02")
    assert [(y["year"], y["n_photos"]) for y in out["years"]] == [(2025, 3)]


def test_feb_29_uses_feb_28_in_normal_years(db):
    with get_conn() as conn:
        for d in ("2027-02-27", "2027-03-01", "2027-03-02"):
            _photo(conn, f"{d}T09:00:00")
        conn.commit()
    out = _years("2028-02-29")  # a leap day; last year had no Feb 29
    assert [(y["year"], y["n_photos"]) for y in out["years"]] == [(2027, 3)]
    assert mem.anchor(2027, date(2028, 2, 29)) == date(2027, 2, 28)


def test_min_photos_drops_thin_years(db):
    with get_conn() as conn:
        _photo(conn, "2025-12-06T10:00:00")
        _photo(conn, "2025-12-06T11:00:00")
        for i in range(3):
            _photo(conn, f"2024-12-0{4 + i}T10:00:00")
        conn.commit()
    assert [y["year"] for y in _years("2026-12-06")["years"]] == [2024]
    assert [y["year"] for y in _years("2026-12-06", min_photos=2)["years"]] == [2025, 2024]


def test_bursts_and_duplicates_show_only_their_pick(db):
    with get_conn() as conn:
        solo = [_photo(conn, f"2025-12-0{4 + i}T10:00:00") for i in range(3)]
        burst = [_photo(conn, f"2025-12-06T12:00:0{i}") for i in range(3)]
        for i, p in enumerate(burst):
            conn.execute(
                "INSERT INTO photo_groups (kind, group_id, photo_id, score, is_best) VALUES ('burst', 1, %s, 1, %s)",
                (p, i == 1),
            )
        conn.commit()
    shown = {p["photo_id"] for p in _years("2026-12-06")["years"][0]["photos"]}
    assert shown == {*solo, burst[1]}


def test_filters_out_blown_exposures_videos_and_frames(db):
    with get_conn() as conn:
        ok = [_photo(conn, "2025-12-06T10:00:00", clip=None), _photo(conn, "2025-12-06T10:01:00", clip=0.5),
              _photo(conn, "2025-12-06T10:02:00", clip=0.1)]  # fmt: skip
        _photo(conn, "2025-12-06T10:03:00", clip=0.51)
        _photo(conn, "2025-12-06T10:04:00", media="video")
        _photo(conn, "2025-12-06T10:05:00", frame=True)
        conn.commit()
    out = _years("2026-12-06")["years"][0]
    assert {p["photo_id"] for p in out["photos"]} == set(ok) and out["n_photos"] == 3


def test_selection_spreads_across_days_instead_of_taking_the_sharpest_n(db):
    with get_conn() as conn:
        busy = [
            _photo(conn, f"2025-12-06T10:{i:02d}:00", sharp=500 - i) for i in range(10)
        ]  # the anchor day, all sharp
        quiet = _photo(conn, "2025-12-08T10:00:00", sharp=1.0)  # a blurry shot two days later
        other = _photo(conn, "2025-12-04T10:00:00", sharp=2.0)
        conn.commit()
    got = [p["photo_id"] for p in _years("2026-12-06", per_year=4)["years"][0]["photos"]]
    assert (
        len(got) == 4 and quiet in got and other in got
    )  # one per day first, then fill from the busy day
    assert (
        got.count(busy[0]) == 1 and busy[0] in got
    )  # and the sharpest of the busy day leads that day
    times = [p["taken_at"] for p in _years("2026-12-06", per_year=4)["years"][0]["photos"]]
    assert times == sorted(times)  # shown in the order they happened


def test_places_summarise_the_year(db):
    with get_conn() as conn:
        for i in range(3):
            _photo(conn, f"2025-12-0{4 + i}T10:00:00", place="Tokyo")
        _photo(conn, "2025-12-06T11:00:00", place="Kyoto")
        conn.commit()
    assert _years("2026-12-06")["years"][0]["places"] == ["Tokyo", "Kyoto"]


def test_trip_anniversaries(db):
    with get_conn() as conn:
        _photo(conn, "2025-12-06T10:00:00")  # make the library start before the trips
        trips = {}
        for name, a, b, n in (
            ("in window", "2024-12-04", "2024-12-10", 5),
            ("spans the date", "2022-12-01", "2022-12-20", 3),
            ("too early", "2023-11-01", "2023-11-10", 4),
            ("too late", "2023-12-12", "2023-12-15", 4),
            ("empty", "2021-12-05", "2021-12-07", 0),
        ):
            aid = uuid.uuid4()
            trips[name] = aid
            conn.execute(
                "INSERT INTO albums (id, title, start_at, end_at) VALUES (%s,%s,%s,%s)",
                (aid, name, f"{a}T00:00:00+00", f"{b}T23:00:00+00"),
            )
            for _ in range(n):
                p = _photo(conn, f"{a}T12:00:00")
                conn.execute(
                    "INSERT INTO album_photos (album_id, photo_id) VALUES (%s,%s)", (aid, p)
                )
        conn.commit()
    out = _years("2026-12-06")["trips"]
    assert [(t["title"], t["years_ago"], t["n_photos"]) for t in out] == [
        ("in window", 2, 5),
        ("spans the date", 4, 3),
    ]


def test_nothing_before_this_year(db):
    assert _years("2026-12-06")["years"] == []  # empty library
    with get_conn() as conn:
        _photo(conn, "2026-12-05T10:00:00")
        conn.commit()
    assert _years("2026-12-06") == {"on": "2026-12-06", "window_days": 3, "years": [], "trips": []}


@pytest.fixture
def client(db) -> TestClient:
    from api.main import create_app

    return TestClient(create_app())


def test_api(client):
    with get_conn() as conn:
        for i in range(3):
            _photo(conn, f"2025-12-0{4 + i}T10:00:00")
        conn.commit()
    r = client.get("/api/memories", params={"on": "2026-12-06"}).json()
    ph = r["years"][0]["photos"][0]
    assert {"photo_id", "thumb_url", "display_url", "path", "taken_at"} <= set(ph)
    assert client.get("/api/memories", params={"on": "nonsense"}).status_code == 422
    assert client.get("/api/memories", params={"window": 99}).status_code == 422
    assert client.get("/api/memories").status_code == 200  # defaults to the server's today
