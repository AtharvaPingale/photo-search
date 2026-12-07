from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np

from api.agent import graph, tools
from api.db.session import get_conn
from api.llm import ChatTurn, ToolCall


def test_aggregate_most_photographed_city(indexed):
    res, ids = tools.run_tool(
        "aggregate",
        {"group_by": "city", "filters": {"date_from": "2025-01-01", "date_to": "2025-12-31"}},
    )
    assert res["groups"][0] == {
        "value": "Chicago",
        "count": 2,
        "example_photo_id": res["groups"][0]["example_photo_id"],
    }
    assert res["groups"][1]["value"] == "Tokyo"
    assert ids  # example ids are recorded as evidence


def test_metadata_templates(indexed):
    res, ids = tools.run_tool(
        "metadata_query", {"template": "first_and_last", "params": {"place": "Chicago"}}
    )
    assert res["total_matching"] == 2
    assert res["last"]["taken_at"].startswith("2025-06-02")
    assert len(ids) == 2
    res, _ = tools.run_tool("metadata_query", {"template": "library_overview", "params": {}})
    assert res["photos"] == "6"


def test_tools_reject_bad_input(indexed):
    res, _ = tools.run_tool("aggregate", {"group_by": "p.id; DROP TABLE photos"})
    assert res["error"] == "invalid arguments"
    res, _ = tools.run_tool(
        "metadata_query", {"template": "raw_sql", "params": {"sql": "DELETE FROM photos"}}
    )
    assert res["error"] == "invalid arguments"
    res, _ = tools.run_tool("nope", {})
    assert "unknown tool" in res["error"]
    # hostile strings are just bound parameters
    res, _ = tools.run_tool("aggregate", {"group_by": "city", "filters": {"place": "x' OR '1'='1"}})
    assert res["total_photos_matching_filters"] == 0
    with get_conn() as conn:
        assert conn.execute("SELECT count(*) n FROM photos").fetchone()["n"] == 6


def test_semantic_search_sort_newest(indexed):
    res, _ = tools.run_tool("semantic_search", {"query": "red", "sort": "newest", "limit": 2})
    dates = [p["taken_at"] for p in res["photos"]]
    assert dates == sorted(dates, reverse=True)


def test_graph_grounds_citations(indexed, monkeypatch):
    """Scripted LLM: one aggregate call, then a final answer citing one real and one invented id."""
    turns = iter(
        [
            ChatTurn("", [ToolCall("c1", "aggregate", {"group_by": "city"})]),
            ChatTurn("Chicago is your most photographed city."),
        ]
    )
    monkeypatch.setattr(graph, "chat_with_tools", lambda *a, **k: next(turns))

    def fake_final(system, user, schema, **kw):
        real = json.loads(user.split("[aggregate] ", 1)[1].split("\n")[0])["groups"][0][
            "example_photo_id"
        ]
        return {
            "answer": "Chicago.",
            "evidence": [
                {"photo_id": real, "note": "Chicago"},
                {"photo_id": "00000000-0000-0000-0000-000000000000", "note": "made up"},
            ],
        }

    monkeypatch.setattr(graph, "complete_json", fake_final)
    graph._graph = None
    ans = graph.run_agent("What is my most photographed city?")
    assert ans.answer == "Chicago."
    assert ans.tool_calls == 1
    assert len(ans.evidence) == 1
    assert ans.invalid_citations == ["00000000-0000-0000-0000-000000000000"]
    assert not ans.grounded


def test_graph_stops_at_tool_budget(indexed, monkeypatch):
    monkeypatch.setattr(
        graph, "chat_with_tools",
        lambda *a, **k: ChatTurn("", [ToolCall("c", "metadata_query", {"template": "library_overview"})]),
    )  # fmt: skip
    monkeypatch.setattr(
        graph, "complete_json", lambda *a, **k: {"answer": "stopped", "evidence": []}
    )
    graph._graph = None
    ans = graph.run_agent("loop forever")
    assert ans.tool_calls == graph.MAX_TOOL_CALLS
    assert ans.answer == "stopped"
    _ = Path


def test_inline_citations_are_harvested_and_checked(indexed, monkeypatch):
    turns = iter(
        [ChatTurn("", [ToolCall("c1", "aggregate", {"group_by": "city"})]), ChatTurn("done")]
    )
    monkeypatch.setattr(graph, "chat_with_tools", lambda *a, **k: next(turns))

    def fake_final(system, user, schema, **kw):
        real = json.loads(user.split("[aggregate] ", 1)[1].split("\n")[0])["groups"][0][
            "example_photo_id"
        ]
        return {"answer": f"Chicago (Photo ID: {real}).", "evidence": []}

    monkeypatch.setattr(graph, "complete_json", fake_final)
    graph._graph = None
    ans = graph.run_agent("most photographed city?")
    assert len(ans.evidence) == 1 and ans.grounded


def _people_in_photos(layout: dict[str, list[str]]) -> None:
    """name -> file names that person appears in. Faces are inserted directly."""
    with get_conn() as conn:
        photos = {
            Path(r["path"]).name: r["id"] for r in conn.execute("SELECT id, path FROM photos")
        }
        names = list(photos)
        for cluster, (person, picks) in enumerate(layout.items()):
            conn.execute(
                "INSERT INTO people (cluster_id, name, aliases, hidden) VALUES (%s, %s, %s, %s)",
                (cluster, person, ["me"] if person == "Atharva" else [], person == "Ex"),
            )
            for i in picks:
                conn.execute(
                    "INSERT INTO faces (id, photo_id, bbox, embedding, cluster_id) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (uuid.uuid4(), photos[names[int(i)]], [0, 0, 9, 9], np.ones(512), cluster),
                )


def test_co_occurrence_and_per_person_counts(indexed):
    _people_in_photos({"Atharva": "0123", "Priya": "012", "Rohan": "3", "Ex": "0123"})
    for who in ("Atharva", "me"):
        res, ids = tools.run_tool(
            "metadata_query", {"template": "co_occurrence", "params": {"person": who}}
        )
        assert res["photos_of_person"] == 4
        assert [(g["name"], g["photos_together"]) for g in res["appears_with"]] == [
            ("Priya", 3),
            ("Rohan", 1),
        ]
        assert len(ids) == 2
    res, _ = tools.run_tool("aggregate", {"group_by": "person"})
    assert {g["value"]: g["count"] for g in res["groups"]} == {
        "Atharva": 4,
        "Priya": 3,
        "Rohan": 1,
    }
    res, _ = tools.run_tool(
        "metadata_query", {"template": "co_occurrence", "params": {"person": "Nobody"}}
    )
    assert "no person" in res["error"]


def test_make_qa_asks_relationship_questions(indexed, tmp_path):
    from eval.agent_eval import make_qa

    _people_in_photos({"Atharva": "0123", "Priya": "012", "Rohan": "3"})
    qa = {q["question"]: q["expected"] for q in make_qa(tmp_path / "qa.jsonl")}
    assert qa["Who do I photograph most together with Atharva?"] == "Priya"
    assert "When was the first photo of Priya?" in qa
