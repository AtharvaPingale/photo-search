-- Trash. Trashing a photo physically moves the file to DATA_DIR/trash and deletes its
-- `photos` row (and, by cascade, its embeddings, captions, faces, group and album
-- membership). So a trashed photo cannot leak into search, albums, counts or the agent: it
-- no longer exists as far as any query is concerned. Restoring moves the file back and
-- re-indexes it. This table is the only record, so it holds everything restore needs.
CREATE TABLE trash (
    id UUID PRIMARY KEY,
    original_path TEXT NOT NULL,
    trash_path TEXT NOT NULL,          -- relative to DATA_DIR (see api.paths)
    thumb_path TEXT,                   -- ditto; kept so the Trash page can show the photo
    file_hash TEXT NOT NULL,
    size_bytes BIGINT,
    taken_at TIMESTAMPTZ,
    width INT,
    height INT,
    reason TEXT NOT NULL CHECK (reason IN ('duplicate', 'burst', 'manual')),
    keeper_id UUID REFERENCES photos(id) ON DELETE SET NULL,   -- the copy that was kept
    trashed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX trash_trashed_at_idx ON trash (trashed_at);
