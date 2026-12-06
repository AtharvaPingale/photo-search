"""Parser-miss log. The LLM is faked: `complete_json` returns what each test says."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from api import llm
from api.cli import app as cli
from api.config import get_settings
from api.main import app
from api.search import misses
from api.search.query_parser import LLM_SCHEMA, clear_parse_cache, clear_vocab_cache, parse_query

# wording the rules don't know, but with a date cue
QUERY = "dogs from two summers ago"


@pytest.fixture
def fake_llm(db, monkeypatch):
    answer = {k: None for k in LLM_SCHEMA["properties"]} | {
        "semantic_query": "dogs",
        "people": [],
        "date_from": "2024-06-01",
        "date_to": "2024-08-31",
    }
    monkeypatch.setattr(llm, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: dict(answer))
    clear_parse_cache()
    clear_vocab_cache()
    yield answer
    clear_parse_cache()


def _groups(**kw):
    return misses.report(**kw)["groups"]


def test_logs_what_only_the_llm_found(fake_llm):
    client = TestClient(app)
    for q in (QUERY, "Dogs  from two summers ago"):
        assert client.post("/api/search", json={"q": q}).status_code == 200
    (group,) = _groups()
    assert group["fields"] == ["date_from", "date_to"]
    assert group["searches"] == 2
    (row,) = group["queries"]
    assert row["rules"]["filters"] == {}
    assert row["llm"]["filters"]["date_from"] == "2024-06-01"
    assert _groups(field="place") == []

    out = CliRunner().invoke(cli, ["parser", "misses"])
    assert out.exit_code == 0 and "date_from, date_to" in out.output
    assert misses.clear() == 1


def test_reruns_other_modes_and_opt_out_are_not_logged(fake_llm, monkeypatch):
    client = TestClient(app)
    client.post("/api/search", json={"q": QUERY, "offset": 50})
    client.post("/api/search", json={"q": QUERY, "parse": "hybrid"})
    client.get("/api/parse", params={"q": QUERY})
    monkeypatch.setattr(get_settings(), "log_parser_misses", False)
    client.post("/api/search", json={"q": QUERY})
    assert _groups() == []


def test_user_filters_are_not_misses_and_do_not_stick_to_the_cache(fake_llm):
    fake_llm.update(date_from=None, date_to=None)
    client = TestClient(app)
    for _ in range(2):  # fresh parse, then cached
        client.post("/api/search", json={"q": QUERY, "filters": {"media": "video"}})
        assert parse_query(QUERY).filters.media is None
    assert _groups() == []


def test_miss_disappears_once_the_rules_cover_it(fake_llm):
    TestClient(app).post("/api/search", json={"q": QUERY})
    # as if a rule had been added: make the logged value what the rules say for this text
    from api.db.session import get_conn

    with get_conn() as conn:
        conn.execute(
            "UPDATE parser_misses SET query = 'dogs summer 2024', query_key = 'dogs summer 2024'"
        )
        conn.commit()
    assert misses.report() == {"groups": [], "covered": 1}
    assert _groups(include_covered=True)[0]["queries"][0]["covered"]


def test_logging_failure_does_not_fail_the_search(fake_llm, monkeypatch):
    def boom(*a):
        raise RuntimeError("db gone")

    monkeypatch.setattr(misses, "_record", boom)
    assert TestClient(app).post("/api/search", json={"q": QUERY}).status_code == 200
