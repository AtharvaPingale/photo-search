"""Trip stories: a few paragraphs about an album, each citing photos, then fact-checked.

The model only sees facts gathered here (days, places, named people, captions) and cites
photos by short labels. Its text is not trusted. A paragraph is kept only if it cites a
real photo and every date, weekday, month, year and capitalised name in it is backed by
the album. One retry with the complaints; what still fails is dropped.

The check is mechanical. It can't tell that "we swam" is made up, and an invented name
that opens a sentence is only caught if the library knows it as a person or place.
"""

from __future__ import annotations

import calendar
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from psycopg.types.json import Jsonb

from api.db.session import Conn, get_conn

MAX_PHOTOS = 30  # photos described to the model, spread across the trip

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
WEEKDAYS = {d.lower(): i for i, d in enumerate(calendar.day_name)}
_MONTH = "|".join(calendar.month_name[1:])
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
# "June 3", "June 3-5", "3 June"; a lone month; ISO dates; years
MONTH_DAY = re.compile(rf"\b({_MONTH})\s+{_DAY}(?!\d)(?:\s*(?:-|–|to|and)\s*{_DAY}(?!\d))?")
DAY_MONTH = re.compile(rf"\b{_DAY}\s+(?:of\s+)?({_MONTH})\b")
ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
YEAR = re.compile(r"\b(19[5-9]\d|20\d\d)\b")
MONTH_WORD = re.compile(rf"\b({_MONTH})\b")
CAPITALISED = re.compile(r"\b[A-Z][\w'’-]*")
# words that are capitalised without naming anything
PLAIN = {"i", "i'm", "i've", "i'd", "i'll", "i’m", "i’ve", "i’d", "i’ll"}

SYSTEM = """You write a short story of a trip from the facts of a photo album.
Write 2 to 4 short paragraphs in the first person plural, plain and concrete.
Each paragraph lists the labels (P1, P2, ...) of the photos it is about.
Use only the dates, places and people given. Never invent a name, a place or an event.
Do not put photo labels in the text."""

SCHEMA = {
    "type": "object",
    "properties": {
        "paragraphs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "photos": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "photos"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["paragraphs"],
    "additionalProperties": False,
}


class StoryError(Exception):
    pass


@dataclass
class Facts:
    days: set[date] = field(default_factory=set)
    words: set[str] = field(default_factory=set)  # lower-cased words a story may capitalise
    known: set[str] = field(default_factory=set)  # every person and place in the library
    labels: dict[str, uuid.UUID] = field(default_factory=dict)
    prompt: str = ""


def _words(text: str) -> set[str]:
    return {w.lower().removesuffix("'s").removesuffix("’s") for w in re.findall(r"[\w'’-]+", text)}


def gather(conn: Conn, album_id: uuid.UUID) -> Facts:
    album = conn.execute("SELECT title FROM albums WHERE id = %s", (album_id,)).fetchone()
    if album is None:
        raise LookupError("no such album")
    photos = conn.execute(
        "SELECT p.id, p.taken_at, p.place_name, p.admin1, p.country, "
        "(SELECT caption FROM captions c WHERE c.photo_id = p.id LIMIT 1) AS caption, "
        "(SELECT array_agg(DISTINCT pe.name) FROM faces f JOIN people pe ON pe.cluster_id = f.cluster_id "
        " WHERE f.photo_id = p.id AND pe.name IS NOT NULL AND NOT pe.hidden) AS people "
        "FROM album_photos ap JOIN photos p ON p.id = ap.photo_id "
        "WHERE ap.album_id = %s AND p.taken_at IS NOT NULL ORDER BY p.taken_at, p.id",
        (album_id,),
    ).fetchall()
    if not photos:
        raise StoryError("this album has no dated photos")
    f = Facts(days={p["taken_at"].date() for p in photos})
    allowed = [album["title"]]
    for p in photos:
        allowed += [p[k] for k in ("place_name", "admin1", "country", "caption") if p[k]]
        allowed += p["people"] or []
    f.words = _words(" ".join(allowed)) | PLAIN
    for r in conn.execute(
        "SELECT name AS v FROM people WHERE name IS NOT NULL UNION "
        "SELECT place_name FROM photos UNION SELECT country FROM photos"
    ):
        if r["v"]:
            f.known.add(r["v"])
    step = max(1.0, len(photos) / MAX_PHOTOS)
    picked = [photos[int(i * step)] for i in range(min(len(photos), MAX_PHOTOS))]
    lines = [f"Album: {album['title']}", f"Photos: {len(photos)}"]
    for n, p in enumerate(picked, 1):
        f.labels[f"P{n}"] = p["id"]
        parts = [
            f"{p['taken_at']:%A %Y-%m-%d %H:%M}",
            ", ".join(x for x in (p["place_name"], p["country"]) if x),
            "with " + ", ".join(p["people"]) if p["people"] else "",
            (p["caption"] or "")[:160],
        ]
        lines.append(f"P{n}: " + " | ".join(x for x in parts if x))
    f.prompt = "\n".join(lines)
    return f


def check_text(text: str, f: Facts) -> list[str]:
    """What in `text` the album doesn't back up."""
    bad: list[str] = []
    month_days = {(d.month, d.day) for d in f.days}
    months = {d.month for d in f.days}
    years = {d.year for d in f.days}
    weekdays = {d.weekday() for d in f.days}
    for m in MONTH_DAY.finditer(text):
        for day in filter(None, (m[2], m[3])):
            if (MONTHS[m[1].lower()], int(day)) not in month_days:
                bad.append(f"no photos on {m[1]} {day}")
    for m in DAY_MONTH.finditer(text):
        if (MONTHS[m[2].lower()], int(m[1])) not in month_days:
            bad.append(f"no photos on {m[1]} {m[2]}")
    for m in ISO.finditer(text):
        if not any(d.isoformat() == m[0] for d in f.days):
            bad.append(f"no photos on {m[0]}")
    bad += [f"wrong year {y}" for y in YEAR.findall(text) if int(y) not in years]
    for m in MONTH_WORD.finditer(text):
        # "May" and "March" also start sentences as ordinary words
        ambiguous = m[1] in ("May", "March") and _starts_sentence(text, m.start())
        if not ambiguous and MONTHS[m[1].lower()] not in months:
            bad.append(f"wrong month {m[1]}")
    for name in f.known:
        if re.search(rf"\b{re.escape(name)}\b", text) and not _words(name) <= f.words:
            bad.append(f"{name} is not in this album")
    for m in CAPITALISED.finditer(text):
        for word in _words(m[0]):
            if word in WEEKDAYS:
                if WEEKDAYS[word] not in weekdays:
                    bad.append(f"no photos on a {m[0]}")
            elif (
                word not in MONTHS and word not in f.words and not _starts_sentence(text, m.start())
            ):
                bad.append(f"unknown name {m[0]}")
    return list(dict.fromkeys(bad))


def _starts_sentence(text: str, i: int) -> bool:
    before = text[:i].rstrip(" \"'“‘(")
    return not before or before[-1] in ".!?\n"


def verify(raw: dict[str, Any], f: Facts) -> tuple[list[dict[str, Any]], list[str]]:
    """(paragraphs that pass, complaints about the rest)"""
    good: list[dict[str, Any]] = []
    complaints: list[str] = []
    for para in raw.get("paragraphs") or []:
        text = str(para.get("text") or "").strip()
        if not text:
            continue
        ids = [str(f.labels[x]) for x in para.get("photos") or [] if x in f.labels]
        bad = check_text(text, f)
        if not ids:
            bad.append("a paragraph cites no photo from the list")
        if bad:
            complaints += bad
        else:
            good.append({"text": text, "photo_ids": list(dict.fromkeys(ids))})
    return good, list(dict.fromkeys(complaints))


def write_story(album_id: uuid.UUID) -> dict[str, Any]:
    from api.llm import complete_json, model_label

    with get_conn() as conn:
        facts = gather(conn, album_id)

    def ask(prompt: str) -> tuple[list[dict[str, Any]], list[str]]:
        raw = complete_json(SYSTEM, prompt, SCHEMA, timeout=120, max_tokens=1500)
        return verify(raw, facts)

    paragraphs, complaints = ask(facts.prompt)
    if complaints:
        retry, again = ask(
            f"{facts.prompt}\n\nYour last attempt was rejected: {'; '.join(complaints[:10])}. "
            "Leave those claims out."
        )
        if len(retry) >= len(paragraphs):
            paragraphs, complaints = retry, again
    if not paragraphs:
        raise StoryError(f"the story failed the fact check: {'; '.join(complaints[:5]) or 'empty'}")
    story = {
        "paragraphs": paragraphs,
        "model": model_label(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with get_conn() as conn:
        conn.execute("UPDATE albums SET story = %s WHERE id = %s", (Jsonb(story), album_id))
        conn.commit()
    return {**story, "problems": complaints}  # what was left out, and why


def carry_over(conn: Conn, old: list[dict[str, Any]]) -> int:
    """`organize` rebuilds auto albums. Give a story to the new album holding nearly the same
    photos, if it still passes the fact check there. `old`: [{story, title, ids}]. The
    caller commits."""
    kept = 0
    albums = conn.execute(
        "SELECT album_id, array_agg(photo_id) AS ids FROM album_photos GROUP BY album_id"
    ).fetchall()
    for o in old:
        before = set(o["ids"])
        best = max(
            albums,
            key=lambda a: len(before & set(a["ids"])) / len(before | set(a["ids"])),
            default=None,
        )
        if best is None or len(before & set(best["ids"])) < 0.8 * len(before | set(best["ids"])):
            continue
        facts = gather(conn, best["album_id"])
        cited = {i for p in o["story"]["paragraphs"] for i in p["photo_ids"]}
        if not cited <= {str(i) for i in best["ids"]}:
            continue
        # the title is regenerated, so check against the old title's words too
        facts.words |= _words(o["title"])
        if any(check_text(p["text"], facts) for p in o["story"]["paragraphs"]):
            continue
        conn.execute(
            "UPDATE albums SET story = %s WHERE id = %s", (Jsonb(o["story"]), best["album_id"])
        )
        kept += 1
    return kept


def forget_stories(conn: Conn, cluster_ids: list[int]) -> None:
    """Drop stories of albums showing these face groups: their text may use a name that
    has just been changed or hidden."""
    conn.execute(
        "UPDATE albums SET story = NULL WHERE story IS NOT NULL AND id IN ("
        "SELECT ap.album_id FROM album_photos ap JOIN faces f ON f.photo_id = ap.photo_id "
        "WHERE f.cluster_id = ANY(%s))",
        (cluster_ids,),
    )
