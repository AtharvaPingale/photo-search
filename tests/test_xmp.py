"""XMP export: it edits files in the user's library, so what it must not touch matters most."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from api.cli import app
from api.config import get_settings
from api.db.session import get_conn
from tests.conftest import make_photo
from workers import media, xmp
from workers.ingest import scan

LIGHTROOM = """<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    crs:Exposure2012="+0.50">
   <dc:subject>
    <rdf:Bag>
     <rdf:li>holiday</rdf:li>
     <rdf:li>Priya</rdf:li>
    </rdf:Bag>
   </dc:subject>
   <dc:description><rdf:Alt><rdf:li xml:lang="x-default">Mine</rdf:li></rdf:Alt></dc:description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


@pytest.fixture
def photo(db, tmp_path: Path) -> Path:
    p = make_photo(tmp_path / "lib" / "a.jpg", (200, 30, 30))
    scan([p.parent])
    return p


def _name(*names: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM faces")
        conn.execute("DELETE FROM people")
        pid = conn.execute("SELECT id FROM photos").fetchone()["id"]
        for i, n in enumerate(names):
            conn.execute("INSERT INTO people (cluster_id, name) VALUES (%s, %s)", (i, n))
            conn.execute(
                "INSERT INTO faces (id, photo_id, bbox, embedding, cluster_id) VALUES (%s,%s,%s,%s,%s)",
                (uuid.uuid4(), pid, [0, 0, 9, 9], np.ones(512), i),
            )


def test_creates_updates_and_removes_only_its_own_tags(photo):
    original = photo.read_bytes()
    side = photo.parent / "a.jpg.xmp"
    assert xmp.export()["create"] == 0 and not side.exists()  # nothing to say

    _name("Rohan & Co")
    assert xmp.export(dry_run=True)["create"] == 1 and not side.exists()
    assert xmp.export()["create"] == 1
    assert "Rohan &amp; Co" in side.read_text()
    assert media.read_keywords(photo) == []  # not read back as the user's keywords
    assert xmp.export()["unchanged"] == 1

    _name("Rohan")
    assert xmp.export()["update"] == 1
    assert "Co" not in side.read_text() and "<rdf:li>Rohan</rdf:li>" in side.read_text()
    _name()
    xmp.export()
    assert "Rohan" not in side.read_text()
    assert photo.read_bytes() == original


def test_merges_into_a_lightroom_sidecar_without_taking_over(photo):
    side = photo.with_suffix(".xmp")
    original = LIGHTROOM.replace(
        "crs:Exposure2012",
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
        'photoshop:SidecarForExtension="JPG" crs:Exposure2012',
    )
    side.write_text(original)
    _name("Priya", "Rohan")
    assert xmp.export()["update"] == 1
    text = side.read_text()
    for kept in ('crs:Exposure2012="+0.50"', "holiday", ">Mine<", 'x:xmptk="Adobe XMP Core"'):
        assert kept in text
    assert media.read_keywords(photo) == ["holiday", "Priya"]
    assert xmp.export()["unchanged"] == 1
    (backup,) = (get_settings().data_dir / "xmp-backups").glob("*a.xmp")
    assert backup.read_text() == original

    _name()  # Priya was the user's keyword before us, so it stays
    xmp.export()
    assert media.read_keywords(photo) == ["holiday", "Priya"]
    assert "Rohan" not in side.read_text()
    backup.unlink()


def test_captions_never_replace_yours(photo):
    side = photo.parent / "a.jpg.xmp"
    first = xmp.merge(None, [], "a red wall", [])
    assert first and "a red wall" in first
    assert xmp.merge(first, [], "a red wall", []) is None
    updated = xmp.merge(first, [], "a crimson wall", [])
    assert updated and "red wall" not in updated and "crimson" in updated
    edited = updated.replace(
        '<rdf:li xml:lang="x-default">a crimson', '<rdf:li xml:lang="x-default">My'
    )
    after = xmp.merge(edited, [], "something else", [])
    assert after and "My wall" in after and "something else" not in after
    assert not side.exists()


def test_new_sidecar_keeps_embedded_keywords_visible(photo, monkeypatch):
    monkeypatch.setattr(media, "_embedded_keywords", lambda p: ["beach"])
    _name("Rohan")
    xmp.export()
    assert media.read_keywords(photo) == ["beach"]


def test_raw_pair_and_broken_sidecars(photo):
    raw = photo.with_suffix(".cr2")
    raw.write_bytes(b"raw")
    photo.with_suffix(".xmp").write_text(LIGHTROOM)  # the RAW's
    assert xmp.sidecar_for(photo).name == "a.jpg.xmp"
    assert xmp.sidecar_for(raw).name == "a.xmp"

    broken = photo.parent / "a.jpg.xmp"
    broken.write_text("<x:xmpmeta><unclosed")
    _name("Rohan")
    out = xmp.export()
    assert len(out["failed"]) == 1 and broken.read_text() == "<x:xmpmeta><unclosed"


def test_cli_asks_before_writing(photo):
    _name("Rohan")
    side = photo.parent / "a.jpg.xmp"
    r = CliRunner().invoke(app, ["xmp", "export"], input="n\n")
    assert r.exit_code != 0 and not side.exists()
    assert CliRunner().invoke(app, ["xmp", "export", "--yes"]).exit_code == 0
    assert side.exists()


def test_two_raws_share_one_sidecar_and_a_jpeg_never_takes_it(photo, tmp_path):
    cr2, dng = photo.with_suffix(".cr2"), photo.with_suffix(".dng")
    assert xmp.sidecar_for(cr2) == xmp.sidecar_for(dng)
    photo.with_suffix(".xmp").write_text(LIGHTROOM)  # its RAW has been trashed
    assert xmp.sidecar_for(photo).name == "a.jpg.xmp"
    _name("Rohan")
    xmp.export()
    assert photo.with_suffix(".xmp").read_text() == LIGHTROOM
    assert media.read_keywords(photo) == ["holiday", "Priya"]  # still inherited


def test_merge_keeps_attribute_line_breaks_and_drops_illegal_characters():
    side = LIGHTROOM.replace('crs:Exposure2012="+0.50"', 'crs:Note="one&#xA;two&#x9;three"')
    out = xmp.merge(side.encode(), ["Ro\x0bhan"], "a\x00b", [])
    assert out and 'crs:Note="one&#xA;two&#x9;three"' in out
    assert "<rdf:li>Rohan</rdf:li>" in out and xmp.minidom.parseString(out)


def test_merge_matches_namespaces_attributes_and_ignores_nested_blocks():
    side = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:core="http://purl.org/dc/elements/1.1/"
     xmlns:mm="urn:mm" xmlns:dc="http://purl.org/dc/elements/1.1/">
   <mm:Pantry><rdf:Bag><rdf:li><rdf:Description>
     <dc:subject><rdf:Bag><rdf:li>ingredient</rdf:li></rdf:Bag></dc:subject>
   </rdf:Description></rdf:li></rdf:Bag></mm:Pantry>
   <core:description><rdf:Alt><rdf:li xml:lang="x-default">Mine</rdf:li></rdf:Alt></core:description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"""
    out = xmp.merge(side, ["Rohan"], "machine caption", [])
    assert out and "machine caption" not in out
    pantry = out[out.index("<mm:Pantry>") : out.index("</mm:Pantry>")]
    assert "Rohan" not in pantry

    # Adobe tools rewrite simple properties as attributes
    ours = xmp.merge(None, [], "old caption", [])
    assert ours
    compact = ours.replace("<ps:Description>old caption</ps:Description>", "").replace(
        'ps:Created="true"', 'ps:Created="true" ps:Description="old caption"'
    )
    new = xmp.merge(compact, [], "new caption", [])
    assert new and "old caption" not in new and new.count("new caption") == 2


def test_no_backup_of_our_own_sidecars_and_uppercase_is_found(photo):
    backups = get_settings().data_dir / "xmp-backups"
    before = set(backups.glob("*")) if backups.exists() else set()
    _name("Rohan")
    xmp.export()
    _name("Priya")
    xmp.export()
    assert (set(backups.glob("*")) if backups.exists() else set()) == before
    side = photo.parent / "a.jpg.xmp"
    side.rename(photo.parent / "a.jpg.XMP")
    assert xmp.sidecar_for(photo).name == "a.jpg.XMP"
