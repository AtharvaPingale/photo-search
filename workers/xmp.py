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

import contextlib
import hashlib
import logging
import os
import re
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
    "photoshop": "http://ns.adobe.com/photoshop/1.0/",
}

EMPTY = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{rdf}">'
    '<rdf:Description rdf:about="" xmlns:ps="{ps}" ps:Created="true"/>'
    "</rdf:RDF></x:xmpmeta>"
).format(**NS)


def _existing(path: Path) -> Path | None:
    """`path`, or the same name with an upper-case extension (cameras and Windows tools)."""
    for p in (path, path.with_suffix(".XMP")):
        if p.exists():
            return p
    return None


def sidecar_for(photo: Path) -> Path:
    """Which sidecar this file's tags go in, existing or to be created."""
    if found := _existing(photo.with_name(photo.name + ".xmp")):
        return found
    stem = _existing(photo.with_suffix(".xmp"))
    if media.media_kind(photo) == "raw":
        return stem or photo.with_suffix(".xmp")  # the Lightroom convention
    # IMG_1.xmp may belong to a RAW, even one that has since been moved or trashed. Another
    # file takes it only if the sidecar says it is for that file type.
    if stem is not None:
        try:
            doc = minidom.parseString(stem.read_bytes())
            if (_value(doc, "photoshop:SidecarForExtension") or "").lower() == photo.suffix[
                1:
            ].lower():
                return stem
        except Exception:
            log.debug("unreadable sidecar %s", stem)
    return photo.with_name(photo.name + ".xmp")


# ------------------------------------------------------------------ DOM helpers
# Properties are matched by namespace, not prefix, and only on the file's own top-level
# descriptions (nested ones describe ingredients, history and so on). A simple property
# may be written as an element or as an attribute.


def _split(name: str) -> tuple[str, str]:
    prefix, local = name.split(":")
    return NS[prefix], local


def _children(node: Any, name: str) -> list[Any]:
    uri, local = _split(name)
    return [
        c
        for c in node.childNodes
        if c.nodeType == c.ELEMENT_NODE and c.namespaceURI == uri and c.localName == local
    ]


def _descriptions(doc: minidom.Document) -> list[Any]:
    uri, local = _split("rdf:RDF")
    return [
        d
        for rdf in doc.getElementsByTagNameNS(uri, local)
        for d in _children(rdf, "rdf:Description")
    ]


def _nodes(doc: minidom.Document, name: str) -> list[Any]:
    return [n for d in _descriptions(doc) for n in _children(d, name)]


def _el(doc: minidom.Document, name: str, text: str | None = None) -> Any:
    e = doc.createElementNS(_split(name)[0], name)
    if text is not None:
        e.appendChild(doc.createTextNode(text))
    return e


def _text(node: Any) -> str:
    return "".join(
        c.data for c in node.childNodes if c.nodeType in (c.TEXT_NODE, c.CDATA_SECTION_NODE)
    ).strip()


def _lis(node: Any) -> list[Any]:
    uri, local = _split("rdf:li")
    return list(node.getElementsByTagNameNS(uri, local))


def _items(doc: minidom.Document, name: str) -> list[str]:
    return [_text(li) for node in _nodes(doc, name) for li in _lis(node)]


def _value(doc: minidom.Document, name: str) -> str | None:
    """A simple or language-alternative property, None if absent."""
    uri, local = _split(name)
    for d in _descriptions(doc):
        if attr := d.getAttributeNodeNS(uri, local):
            return attr.value.strip()
    for node in _nodes(doc, name):
        return "".join(_text(li) for li in _lis(node)) if _lis(node) else _text(node)
    return None


def _remove(node: Any) -> None:
    parent = node.parentNode
    before = node.previousSibling
    if before is not None and before.nodeType == before.TEXT_NODE and not before.data.strip():
        parent.removeChild(before)  # its indentation
    parent.removeChild(node)


def _delete(doc: minidom.Document, name: str) -> None:
    uri, local = _split(name)
    for d in _descriptions(doc):
        if d.getAttributeNodeNS(uri, local):
            d.removeAttributeNS(uri, local)
    for node in _nodes(doc, name):
        _remove(node)


def _property(doc: minidom.Document, name: str) -> Any:
    if found := _nodes(doc, name):
        return found[0]
    descriptions = _descriptions(doc)
    if not descriptions:
        raise ValueError("not an XMP file")
    d = descriptions[0]
    prefix = name.split(":")[0]
    declared = d.getAttribute(f"xmlns:{prefix}")
    if declared and declared != NS[prefix]:
        raise ValueError(f"the sidecar uses the {prefix}: prefix for something else")
    d.setAttributeNS("http://www.w3.org/2000/xmlns/", f"xmlns:{prefix}", NS[prefix])
    node = _el(doc, name)
    d.appendChild(node)
    return node


def _bag(doc: minidom.Document, name: str, remove: list[str], add: list[str]) -> list[str]:
    """Take our old values out, put the new ones in. Returns those that are ours now
    (a value you already had stays yours)."""
    for node in _nodes(doc, name):
        for li in _lis(node):
            if _text(li) in remove:
                _remove(li)
    have = set(_items(doc, name))
    new = [v for v in add if v not in have]
    if new:
        node = _property(doc, name)
        bags = _children(node, "rdf:Bag") or _children(node, "rdf:Seq")
        bag = bags[0] if bags else node.appendChild(_el(doc, "rdf:Bag"))
        for v in new:
            bag.appendChild(_el(doc, "rdf:li", v))
    for node in _nodes(doc, name):
        if not _lis(node):
            _remove(node)
    return new


def _tags(doc: minidom.Document) -> list[Any]:
    """Everything we might change, ignoring order and layout."""
    lists = ("dc:subject", "Iptc4xmpExt:PersonInImage", "ps:Subjects", "ps:Persons")
    return [sorted(_items(doc, n)) for n in lists] + [
        _value(doc, "dc:description"),
        _value(doc, "ps:Description"),
    ]


# XML 1.0 can't hold these at all
_ILLEGAL = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
# minidom writes line breaks and tabs literally, which parsers read back as spaces
_KEEP = {"\n": ("\ue000", "&#xA;"), "\r": ("\ue001", "&#xD;"), "\t": ("\ue002", "&#x9;")}


def _clean(value: str) -> str:
    return _ILLEGAL.sub("", value).strip()


def _serialise(doc: minidom.Document) -> str:
    def protect(node: Any) -> None:
        if node.nodeType != node.ELEMENT_NODE:
            return
        for i in range(node.attributes.length):
            attr = node.attributes.item(i)
            for char, (mark, _) in _KEEP.items():
                if char in attr.value:
                    attr.value = attr.value.replace(char, mark)
        for child in node.childNodes:
            protect(child)

    protect(doc.documentElement)
    out = "".join(n.toxml() + "\n" for n in doc.childNodes)
    for _, (mark, entity) in _KEEP.items():
        out = out.replace(mark, entity)
    minidom.parseString(out.encode())  # never replace a sidecar with something unreadable
    return out


def merge(
    xml: str | bytes | None, people: list[str], caption: str | None, keywords: list[str]
) -> str | None:
    """The sidecar's new content, or None if nothing needs to change. `keywords` are the
    ones the photo already has, copied into a sidecar we create so it doesn't hide them."""
    people = [c for p in people if (c := _clean(p))]
    caption = _clean(caption) or None if caption else None
    if xml is None and not people and not caption:
        return None
    doc = minidom.parseString(xml if xml is not None else EMPTY)
    before = _tags(doc)
    if xml is None:
        _bag(doc, "dc:subject", [], [c for k in keywords if (c := _clean(k))])

    old_subjects, old_people = _items(doc, "ps:Subjects"), _items(doc, "ps:Persons")
    mine_subjects = _bag(doc, "dc:subject", old_subjects, people)
    mine_people = _bag(doc, "Iptc4xmpExt:PersonInImage", old_people, people)
    _bag(doc, "ps:Subjects", old_subjects, mine_subjects)
    _bag(doc, "ps:Persons", old_people, mine_people)

    ours = _value(doc, "ps:Description")
    current = _value(doc, "dc:description")
    if current is None or (ours is not None and current == ours):
        _delete(doc, "dc:description")
        _delete(doc, "ps:Description")
        if caption:
            alt = _el(doc, "rdf:Alt")
            li = _el(doc, "rdf:li", caption)
            li.setAttributeNS("http://www.w3.org/XML/1998/namespace", "xml:lang", "x-default")
            alt.appendChild(li)
            _property(doc, "dc:description").appendChild(alt)
            _property(doc, "ps:Description").appendChild(doc.createTextNode(caption))
    else:
        _delete(doc, "ps:Description")  # you edited it: it's yours now

    if _tags(doc) == before and xml is not None:
        return None
    return _serialise(doc)


# ------------------------------------------------------------------ export


def _backup(sidecar: Path) -> None:
    """Keep the sidecar as it was before we first touched it. Ones we created have no
    "before", and copying them would keep names around after `faces wipe`."""
    if b"ps:Created=" in sidecar.read_bytes():
        return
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
            st = target.stat()
            with contextlib.suppress(OSError):  # the container runs as root; keep your ownership
                os.chown(tmp, st.st_uid, st.st_gid)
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
    # two RAWs with one stem share a sidecar: write what both say, once
    targets: dict[Path, list[tuple[Path, dict[str, Any]]]] = {}
    for r in rows:
        photo = Path(r["path"])
        if not photo.exists():
            out["missing"] += 1
            continue
        targets.setdefault(sidecar_for(photo), []).append((photo, r))
    for i, (sidecar, members) in enumerate(targets.items()):
        if progress and i % 100 == 0:
            progress("xmp", i, len(targets))
        photo = members[0][0]
        try:
            exists = sidecar.exists()
            old = sidecar.read_bytes() if exists else None
            people = sorted({n for _, r in members for n in r["people"] or []})
            caption = next((r["caption"] for _, r in members if r["caption"]), None)
            if not captions or any(media.has_embedded_description(p) for p, _ in members):
                caption = None  # a sidecar caption would hide the one inside the file
            keywords = [] if exists or not (people or caption) else media.read_keywords(photo)
            new = merge(old, people, caption, keywords)
            if new is None:
                out["unchanged"] += len(members)
                continue
            if not dry_run:
                if exists:
                    _backup(sidecar)
                _write(sidecar, new)
            out["update" if exists else "create"] += 1
        except Exception as e:  # one bad file must not stop the rest
            out["failed"].append({"path": str(photo), "error": f"{type(e).__name__}: {e}"})
    return out
