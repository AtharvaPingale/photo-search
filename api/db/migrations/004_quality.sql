-- Photo quality signals.
--   exposure_clip  fraction of pixels that are blown out or crushed (computed at ingest)
--   quality        learned score: a linear model over sharpness, exposure and the image embedding
--   quality_model  which image model's embedding produced it. Scores from different
--                  embedding spaces are not comparable, so a model switch invalidates them.
ALTER TABLE photos ADD COLUMN exposure_clip REAL;
ALTER TABLE photos ADD COLUMN quality REAL;
ALTER TABLE photos ADD COLUMN quality_model TEXT;

-- "Which of these is the best shot?" labels, one label_set per judged group.
-- Keyed by photo, not by photo_groups.group_id: group ids are renumbered every time
-- `organize` runs, so a label that pointed at a group id would silently drift.
CREATE TABLE quality_labels (
    label_set UUID NOT NULL,
    photo_id UUID NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    is_best BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (label_set, photo_id)
);
CREATE INDEX quality_labels_photo_idx ON quality_labels (photo_id);
-- at most one winner per set
CREATE UNIQUE INDEX quality_labels_one_best ON quality_labels (label_set) WHERE is_best;
