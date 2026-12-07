"""Trip stories. The LLM is scripted; the fact check is the thing under test."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import llm
from api.db.session import get_conn
from api.main import app
from tests.conftest import make_photo
from workers import faces, stories
from workers.ingest import scan
from workers.organize import build_albums

FACTS = stories.Facts(
    days={date(2025, 6, 3), date(2025, 6, 4)},  # a Tuesday and a Wednesday
    words={"tokyo", "japan", "priya"} | stories.PLAIN,
    known={"Tokyo", "Chicago", "Priya", "Rohan"},
)


@pytest.mark.parametrize(
    "text",
    [
        "We reached Tokyo on Tuesday, June 3, 2025. Priya and I walked.",
        "From June 3-4 we stayed in Japan.",
        "May the lights never go out. On 4 June it rained in Priya's favourite street.",
    ],
)
def test_supported_text_passes(text):
    assert stories.check_text(text, FACTS) == []


@pytest.mark.parametrize(
    "text,complaint",
    [
        ("We landed on June 9.", "June 9"),
        ("It was a lovely Saturday.", "Saturday"),
        ("That was in 2024.", "2024"),
        ("The July heat was heavy.", "July"),
        ("Then we met Rohan.", "Rohan"),
        ("Chicago was next.", "Chicago"),
        ("We took a train to Kyoto.", "Kyoto"),
        ("It started on 2025-06-09.", "2025-06-09"),
    ],
)
def test_unsupported_claims_are_caught(text, complaint):
    assert any(complaint in c for c in stories.check_text(text, FACTS))


@pytest.fixture
def album(db, tmp_path):
    for i in range(4):
        make_photo(tmp_path / f"{i}.jpg", (40 * i, 90, 90), taken=datetime(2025, 6, 3, 10 + i))
    scan([tmp_path])
    build_albums(min_photos=3, llm_titles=False)
    with get_conn() as conn:
        return conn.execute("SELECT id FROM albums").fetchone()["id"]


def _script(monkeypatch, *answers):
    replies = iter(answers)
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: {"paragraphs": next(replies)})


def _para(text, *photos):
    return {"text": text, "photos": list(photos)}


def test_story_keeps_only_verified_paragraphs_and_survives_organize(album, monkeypatch):
    good = _para("We spent June 3 taking pictures.", "P1", "P99")
    bad = _para("Then we flew to Kyoto.", "P2")
    _script(monkeypatch, [good, bad], [good, bad])
    client = TestClient(app)
    out = client.post(f"/api/albums/{album}/story").json()
    assert [p["text"] for p in out["paragraphs"]] == [good["text"]]
    assert len(out["paragraphs"][0]["photo_ids"]) == 1 and "Kyoto" in out["problems"][0]

    build_albums(min_photos=3, llm_titles=False)  # new album ids
    (a,) = client.get("/api/albums").json()
    assert a["id"] != str(album)
    assert client.get(f"/api/albums/{a['id']}").json()["story"]["paragraphs"]

    faces.wipe_faces()
    assert client.get(f"/api/albums/{a['id']}").json()["story"] is None


def test_story_that_never_passes_is_not_saved(album, monkeypatch):
    bad = _para("We saw Paris and Rome.", "P1")
    _script(monkeypatch, [bad], [bad])
    client = TestClient(app)
    assert client.post(f"/api/albums/{album}/story").status_code == 422
    assert client.get(f"/api/albums/{album}").json()["story"] is None


def test_no_llm_is_a_503(album):
    assert TestClient(app).post(f"/api/albums/{album}/story").status_code == 503


def test_renaming_a_person_drops_stories_that_may_name_them(album):
    with get_conn() as conn:
        pid = conn.execute("SELECT id FROM photos LIMIT 1").fetchone()["id"]
        conn.execute("INSERT INTO people (cluster_id, name) VALUES (1, 'Priya')")
        conn.execute(
            "INSERT INTO faces (id, photo_id, bbox, embedding, cluster_id) "
            "VALUES (gen_random_uuid(), %s, '{0,0,9,9}', %s, 1)",
            (pid, np.ones(512)),
        )
        conn.execute("UPDATE albums SET story = '{\"paragraphs\": []}'")
        conn.commit()

    def story():
        with get_conn() as conn:
            return conn.execute("SELECT story FROM albums").fetchone()["story"]

    faces.name_cluster(1, "Priya", ["P"])  # aliases only
    assert story() is not None
    faces.name_cluster(1, "Priya", hidden=True)
    assert story() is None
