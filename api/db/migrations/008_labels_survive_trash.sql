-- Best-shot labels must outlive "keep the best, trash the rest". The cascade deleted the
-- losers' labels, which are the training signal. Now a label stays, and trashing copies the
-- features training needs onto it.
ALTER TABLE quality_labels DROP CONSTRAINT quality_labels_photo_id_fkey;
ALTER TABLE quality_labels ADD COLUMN sharpness REAL;
ALTER TABLE quality_labels ADD COLUMN exposure_clip REAL;
ALTER TABLE quality_labels ADD COLUMN embed_model TEXT;
ALTER TABLE quality_labels ADD COLUMN embedding VECTOR;
-- so restore can point the labels at the re-indexed photo
ALTER TABLE trash ADD COLUMN photo_id UUID;
