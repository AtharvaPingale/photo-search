"""Write people tags and captions into XMP sidecars, so they outlive this app.

Only sidecars are written, never originals. People go to Iptc4xmpExt:PersonInImage and
dc:subject, the caption to dc:description. Everything added is also listed under our own
`ps:` namespace, which is how a later export updates or removes exactly that, and how
ingest knows not to read our tags back as yours.

An existing sidecar (Lightroom, darktable) is merged into: other content is kept, a
description you wrote is never replaced, and the file is copied to DATA_DIR/xmp-backups
before its first change. An unreadable sidecar is left alone.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.dom import minidom

from api.config import get_settings
from api.db.session import get_conn
from workers import media

log = logging.getLogger(__name__)

NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "Iptc4xmpExt": "http://iptc.org/std/Iptc4xmpExt/2008-02-29/",
    "ps": "urn:photo-search:xmp:1.0",
}

EMPTY = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{rdf}">'
    '<rdf:Description rdf:about="" xmlns:ps="{ps}" ps:Created="true"/>'
    "</rdf:RDF></x:xmpmeta>"
).format(**NS)


def sidecar_for(photo: Path, listing: dict[Path, list[Path]] | None = None) -> Path:
    """The sidecar that belongs to this file alone, existing or to be created."""
    full = photo.with_name(photo.name + ".xmp")
    if full.exists():
        return full
    stem = photo.with_suffix(".xmp")
    if media.media_kind(photo) == "raw":
        return stem  # the Lightroom convention
    listing = {} if listing is None else listing  # one directory read per folder
    if photo.parent not in listing:
        listing[photo.parent] = [
            p for p in photo.parent.iterdir() if media.media_kind(p) in ("raw", "image")
        ]
    shared = any(p != photo and p.stem == photo.stem for p in listing[photo.parent])
    # IMG_1.xmp next to IMG_1.CR2 + IMG_1.JPG is the RAW's
    return stem if stem.exists() and not shared else full


# ------------------------------------------------------------------ DOM helpers


def _el(doc: minidom.Document, name: str, text: str | None = None) -> minidom.Element:
    e = doc.createElement(name)
    if text is not None:
        e.appendChild(doc.createTextNode(text))
    return e


def _text(node: minidom.Node) -> str:
    return "".join(c.data for c in node.childNodes if c.nodeType == c.TEXT_NODE).strip()


def _find(doc: minidom.Document, name: str) -> minidom.Element | None:
    found = doc.getElementsByTagName(name)
    return found[0] if found else None


def _items(doc: minidom.Document, name: str) -> list[str]:
    node = _find(doc, name)
    return [_text(li) for li in node.getElementsByTagName("rdf:li")] if node else []


def _remove(node: minidom.Node) -> None:
    parent: Any = node.parentNode
    before = node.previousSibling
    if before is not None and before.nodeType == before.TEXT_NODE and not before.data.strip():
        parent.removeChild(before)  # its indentation
    parent.removeChild(node)


def _description(doc: minidom.Document) -> minidom.Element:
    d = _find(doc, "rdf:Description")
    if d is None:
        rdf = _find(doc, "rdf:RDF")
        if rdf is None:
            raise ValueError("not an XMP file")
        d = _el(doc, "rdf:Description")
        d.setAttribute("rdf:about", "")
        rdf.appendChild(d)
    return d


def _property(doc: minidom.Document, name: str) -> minidom.Element:
    node = _find(doc, name)
    if node is None:
        d = _description(doc)
        prefix = name.split(":")[0]
        d.setAttribute(f"xmlns:{prefix}", NS[prefix])
        node = _el(doc, name)
        d.appendChild(node)
    return node


def _bag(doc: minidom.Document, name: str, remove: list[str], add: list[str]) -> list[str]:
    """Take our old values out, put the new ones in. Returns those that are ours now
    (a value you already had stays yours)."""
    node = _find(doc, name)
    if node is not None:
        for li in list(node.getElementsByTagName("rdf:li")):
            if _text(li) in remove:
                _remove(li)
    have = set(_items(doc, name))
    new = [v for v in add if v not in have]
    if new:
        node = _property(doc, name)
        bags = node.getElementsByTagName("rdf:Bag") or node.getElementsByTagName("rdf:Seq")
        bag = bags[0] if bags else node.appendChild(_el(doc, "rdf:Bag"))
        for v in new:
            bag.appendChild(_el(doc, "rdf:li", v))
    elif (node := _find(doc, name)) is not None and not _items(doc, name):
        _remove(node)
    return new


def _tags(doc: minidom.Document) -> list[list[str]]:
    """Everything we might change, ignoring order and layout."""
    names = (
        "dc:subject",
        "Iptc4xmpExt:PersonInImage",
        "dc:description",
        "ps:Subjects",
        "ps:Persons",
    )
    marker = _find(doc, "ps:Description")
    return [sorted(_items(doc, n)) for n in names] + [[_text(marker)] if marker else []]


def merge(
    xml: str | None, people: list[str], caption: str | None, keywords: list[str]
) -> str | None:
    """The sidecar's new content, or None if nothing needs to change. `keywords` are the
    file's embedded ones, copied into a sidecar we create so it doesn't hide them."""
    if xml is None and not people and not caption:
        return None
    doc = minidom.parseString(xml if xml is not None else EMPTY)
    before = _tags(doc)
    if xml is None:
        _bag(doc, "dc:subject", [], keywords)

    old_subjects, old_people = _items(doc, "ps:Subjects"), _items(doc, "ps:Persons")
    mine_subjects = _bag(doc, "dc:subject", old_subjects, people)
    mine_people = _bag(doc, "Iptc4xmpExt:PersonInImage", old_people, people)
    _bag(doc, "ps:Subjects", old_subjects, mine_subjects)
    _bag(doc, "ps:Persons", old_people, mine_people)

    marker = _find(doc, "ps:Description")
    old_caption = _text(marker) if marker is not None else None
    current = _find(doc, "dc:description")
    current_text = "".join(_items(doc, "dc:description")) if current is not None else None
    if current is None or (old_caption is not None and current_text == old_caption):
        if current is not None:
            _remove(current)
        if marker is not None:
            _remove(marker)
        if caption:
            alt = _el(doc, "rdf:Alt")
            li = _el(doc, "rdf:li", caption)
            li.setAttribute("xml:lang", "x-default")
            alt.appendChild(li)
            _property(doc, "dc:description").appendChild(alt)
            _property(doc, "ps:Description").appendChild(doc.createTextNode(caption))
    elif marker is not None:
        _remove(marker)  # you edited it: it's yours now

    if _tags(doc) == before and xml is not None:
        return None
    return "".join(n.toxml() + "\n" for n in doc.childNodes)


# ------------------------------------------------------------------ export


def _backup(sidecar: Path) -> None:
    """Keep the sidecar as it was before we first touched it."""
    key = hashlib.sha1(str(sidecar).encode()).hexdigest()[:16]
    dest = get_settings().data_dir / "xmp-backups" / f"{key}_{sidecar.name}"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sidecar, dest)


def _write(sidecar: Path, content: str) -> None:
    target = sidecar.resolve()  # keep a symlinked sidecar a symlink
    tmp = target.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if target.exists():
            shutil.copymode(target, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def export(
    *,
    dry_run: bool = False,
    captions: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Bring every photo's sidecar up to date. Names that are gone (renamed, hidden,
    wiped) are removed again, as are captions with captions=False."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT p.path, "
            "(SELECT array_agg(DISTINCT pe.name ORDER BY pe.name) FROM faces f "
            " JOIN people pe ON pe.cluster_id = f.cluster_id "
            " WHERE f.photo_id = p.id AND pe.name IS NOT NULL AND NOT pe.hidden) AS people, "
            "(SELECT caption FROM captions c WHERE c.photo_id = p.id ORDER BY c.model LIMIT 1) AS caption "
            "FROM photos p WHERE p.media_type = 'image' AND NOT p.is_video_frame AND p.error IS NULL "
            "ORDER BY p.path"
        ).fetchall()
    out: dict[str, Any] = {"create": 0, "update": 0, "unchanged": 0, "missing": 0, "failed": []}
    listing: dict[Path, list[Path]] = {}
    for i, r in enumerate(rows):
        photo = Path(r["path"])
        if progress and i % 100 == 0:
            progress("xmp", i, len(rows))
        if not photo.exists():
            out["missing"] += 1
            continue
        try:
            sidecar = sidecar_for(photo, listing)
            exists = sidecar.exists()
            old = sidecar.read_bytes().decode("utf-8-sig") if exists else None
            people = r["people"] or []
            caption = r["caption"] if captions else None
            keywords = [] if exists or not (people or caption) else media.read_keywords(photo)
            new = merge(old, people, caption, keywords)
            if new is None:
                out["unchanged"] += 1
                continue
            if not dry_run:
                if exists:
                    _backup(sidecar)
                _write(sidecar, new)
            out["update" if exists else "create"] += 1
        except Exception as e:  # one bad file must not stop the rest
            out["failed"].append({"path": str(photo), "error": f"{type(e).__name__}: {e}"})
    return out
