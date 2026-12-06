-- Searches where the LLM filled a filter the rule parser missed (see api/search/misses.py).
-- One row per distinct query; repeats bump `searches`.
CREATE TABLE parser_misses (
    query_key  text PRIMARY KEY,            -- lower-cased, whitespace collapsed
    query      text NOT NULL,
    parsed_on  date NOT NULL,               -- "today" for relative dates
    fields     text[] NOT NULL,             -- filters only the LLM filled
    rules      jsonb NOT NULL,              -- {semantic, filters}
    llm        jsonb NOT NULL,              -- {semantic, filters}: what the search used
    searches   int NOT NULL DEFAULT 1,
    first_seen timestamptz NOT NULL DEFAULT now(),
    last_seen  timestamptz NOT NULL DEFAULT now()
);
