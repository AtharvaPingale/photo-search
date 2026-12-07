-- "Is this Rohan?" answered with no. Stored per face, not per cluster, because cluster ids
-- are reassigned by re-clustering. Goes away with the faces (wipe, trash, deleted photo).
CREATE TABLE face_suggestion_rejections (
    face_id   UUID NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INT NOT NULL,              -- people.cluster_id of the named person
    PRIMARY KEY (face_id, person_id)
);
