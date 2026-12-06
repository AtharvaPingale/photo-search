"""On this day: photos and trips from around today's date in earlier years.

For each past year there is one anchor date (the same month and day). A photo belongs to
that year's memory if it was taken within `window` days of the anchor, so a window that
straddles New Year works (Jan 2 pulls in Dec 30 of the year before).

What goes in the strip:
  * only the best of each burst and duplicate group, so one moment isn't shown five times
  * nothing mostly blown out or crushed
  * photos spread across the days of the window (round robin, nearest the anchor first)
    rather than the N "best" ones. Sharpness is only a tie-break within a day: it isn't
    comparable between different scenes, and the learned quality score (workers.quality) was
    only trained on within-burst contrasts, so neither is a basis for ranking across a library.

Dates are camera wall-clock time (see migration 001), so "today" must be the viewer's local
date, which is why the client sends it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
from typing import Any

from api.db.session import Conn
from api.urls import display_url, thumb_url

MAX_CLIP = 0.5  # drop photos that are more than half blown-out or crushed


def anchor(year: int, today: date) -> date:
    try:
        return date(year, today.month, today.day)
    except ValueError:  # Feb 29 in a non-leap year
        return date(year, 2, 28)


def _years_back(conn: Conn, today: date) -> list[int]:
    row = conn.execute(
        "SELECT min(taken_at)::date AS first FROM photos WHERE taken_at IS NOT NULL"
    ).fetchone()
    first = row["first"] if row else None
    if first is None or first.year >= today.year:
        return []
    return list(range(today.year - 1, first.year - 1, -1))


def _pick(
    by_day: dict[date, list[dict[str, Any]]], anchor_day: date, n: int
) -> list[dict[str, Any]]:
    """Round-robin across days, nearest the anchor first, sharpest first within a day."""
    days = sorted(by_day, key=lambda d: (abs((d - anchor_day).days), d))
    queues = {
        d: sorted(by_day[d], key=lambda r: (-(r["sharpness"] or 0.0), str(r["id"]))) for d in days
    }
    out: list[dict[str, Any]] = []
    while len(out) < n and any(queues.values()):
        for d in days:
            if queues[d] and len(out) < n:
                out.append(queues[d].pop(0))
    return sorted(out, key=lambda r: (r["taken_at"], str(r["id"])))


def memories(
    conn: Conn, today: date, *, window: int = 3, per_year: int = 12, min_photos: int = 3
) -> dict[str, Any]:
    years = _years_back(conn, today)
    out: dict[str, Any] = {"on": today.isoformat(), "window_days": window, "years": [], "trips": []}
    if not years:
        return out
    anchors = [anchor(y, today) for y in years]

    rows = conn.execute(
        """
        SELECT p.id, p.path, p.file_hash, p.taken_at, p.place_name, p.sharpness, m.anchor
        FROM photos p
        JOIN LATERAL (
            SELECT a AS anchor FROM unnest(%(anchors)s::date[]) a
            WHERE p.taken_at::date BETWEEN a - %(w)s::int AND a + %(w)s::int LIMIT 1
        ) m ON TRUE
        WHERE p.taken_at >= %(lo)s AND p.taken_at < %(hi)s
          AND p.media_type = 'image' AND NOT p.is_video_frame AND p.error IS NULL
          AND (p.exposure_clip IS NULL OR p.exposure_clip <= %(clip)s)
          AND NOT EXISTS (SELECT 1 FROM photo_groups g WHERE g.photo_id = p.id AND NOT g.is_best)
        """,
        {
            "anchors": anchors, "w": window, "clip": MAX_CLIP,
            "lo": min(anchors) - timedelta(days=window), "hi": max(anchors) + timedelta(days=window + 1),
        },
    ).fetchall()  # fmt: skip

    by_anchor: dict[date, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_anchor[r["anchor"]].append(r)
    for a in sorted(by_anchor, reverse=True):
        rs = by_anchor[a]
        if len(rs) < min_photos:
            continue
        by_day: dict[date, list[dict[str, Any]]] = defaultdict(list)
        for r in rs:
            by_day[r["taken_at"].date()].append(r)
        places = [
            p for p, _ in Counter(r["place_name"] for r in rs if r["place_name"]).most_common(2)
        ]
        out["years"].append(
            {
                "year": a.year,
                "years_ago": today.year - a.year,
                "n_photos": len(rs),
                "places": places,
                "photos": [
                    {
                        "photo_id": r["id"], "path": r["path"], "taken_at": r["taken_at"],
                        "place_name": r["place_name"],
                        "thumb_url": thumb_url(r["id"], r["file_hash"]),
                        "display_url": display_url(r["id"], r["file_hash"]),
                    }
                    for r in _pick(by_day, a, per_year)
                ],
            }
        )  # fmt: skip

    trips = conn.execute(
        """
        SELECT al.id, al.title, al.summary, al.start_at, al.end_at, al.place_name, al.cover_photo_id,
               m.anchor, (SELECT count(*) FROM album_photos ap WHERE ap.album_id = al.id) AS n_photos
        FROM albums al
        JOIN LATERAL (
            SELECT a AS anchor FROM unnest(%(anchors)s::date[]) a
            WHERE al.start_at::date <= a + %(w)s::int AND coalesce(al.end_at, al.start_at)::date >= a - %(w)s::int
            ORDER BY a DESC LIMIT 1
        ) m ON TRUE
        WHERE al.start_at IS NOT NULL
        ORDER BY m.anchor DESC, al.start_at
        """,
        {"anchors": anchors, "w": window},
    ).fetchall()
    out["trips"] = [
        {
            "album_id": t["id"], "title": t["title"], "summary": t["summary"], "place_name": t["place_name"],
            "start_at": t["start_at"], "end_at": t["end_at"], "n_photos": t["n_photos"],
            "years_ago": today.year - t["anchor"].year,
            "cover_url": thumb_url(t["cover_photo_id"], size=512) if t["cover_photo_id"] else None,
        }
        for t in trips
        if t["n_photos"]
    ]  # fmt: skip
    return out
