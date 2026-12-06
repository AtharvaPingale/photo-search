"""Parser-miss log: which filters did only the LLM find?

An LLM parse costs seconds and a rule costs 0.1 ms, so every search where the LLM
filled a filter the rules didn't is a candidate for a new rule. Only searches typed
into the app in "auto" mode are logged (not evals, not the agent), and only locally.
A logged miss is a candidate, not ground truth: the LLM can be wrong too.

`report()` re-runs the current rules over the log, so a miss disappears from the
list once a rule covers it.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from psycopg.types.json import Jsonb

from api.config import get_settings
from api.db.session import get_conn
from api.search.engine import SearchRequest, SearchResponse
from api.search.query_parser import ParsedQuery, Vocab, load_vocab, parse_query

log = logging.getLogger(__name__)


def _filled(p: ParsedQuery) -> dict[str, Any]:
    return {k: v for k, v in p.filters.model_dump(mode="json").items() if v not in (None, [])}


def record(req: SearchRequest, resp: SearchResponse) -> None:
    """Log this search if the LLM added something. Never fails the search."""
    parsed = resp.parsed
    # later pages and 👍/👎 reruns are the same search, not a new one
    rerun = req.offset or req.positive_ids or req.negative_ids
    if req.parse != "auto" or parsed.source != "llm" or rerun:
        return
    if not get_settings().log_parser_misses:
        return
    try:
        _record(req, parsed)
    except Exception:
        log.warning("could not log parser miss", exc_info=True)


def _record(req: SearchRequest, parsed: ParsedQuery) -> None:
    query = req.q.strip()
    today = date.today()
    rules = parse_query(query, "rules", today=today)
    by_rules = _filled(rules)
    # filters the caller sent (chips, map area) came from the user, not the LLM
    by_user = (
        {k for k, v in req.filters.model_dump().items() if v not in (None, [])}
        if req.filters
        else set()
    )
    added = {k: v for k, v in _filled(parsed).items() if k not in by_rules and k not in by_user}
    if not added:
        return
    llm_filters = {k: v for k, v in _filled(parsed).items() if k not in by_user}
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO parser_misses (query_key, query, parsed_on, fields, rules, llm) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (query_key) DO UPDATE SET "
            "query = excluded.query, parsed_on = excluded.parsed_on, fields = excluded.fields, "
            "rules = excluded.rules, llm = excluded.llm, "
            "searches = parser_misses.searches + 1, last_seen = now()",
            (
                " ".join(query.lower().split()),
                query,
                today,
                sorted(added),
                Jsonb({"semantic": rules.semantic, "filters": by_rules}),
                Jsonb({"semantic": parsed.semantic, "filters": llm_filters}),
            ),
        )
        conn.commit()


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return a == b


def _covered(row: dict[str, Any], vocab: Vocab) -> bool:
    """Do today's rules now find everything the LLM added, with the same values?"""
    now = _filled(parse_query(row["query"], "rules", vocab=vocab, today=row["parsed_on"]))
    return all(_same(now.get(f), row["llm"]["filters"][f]) for f in row["fields"])


def report(field: str | None = None, include_covered: bool = False) -> dict[str, Any]:
    """Misses grouped by which filters the LLM added, most searched group first."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM parser_misses ORDER BY searches DESC, last_seen DESC"
        ).fetchall()
    vocab = load_vocab(fresh=True)
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    covered = 0
    for r in rows:
        if field and field not in r["fields"]:
            continue
        r["covered"] = _covered(r, vocab)
        covered += r["covered"]
        if include_covered or not r["covered"]:
            groups.setdefault(tuple(r["fields"]), []).append(r)
    out = [
        {"fields": list(k), "searches": sum(r["searches"] for r in v), "queries": v}
        for k, v in groups.items()
    ]
    out.sort(key=lambda g: (-g["searches"], g["fields"]))
    return {"groups": out, "covered": covered}


def clear() -> int:
    with get_conn() as conn:
        n = conn.execute("DELETE FROM parser_misses").rowcount
        conn.commit()
    return n
