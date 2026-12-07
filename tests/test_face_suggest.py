"""Name suggestions. Faces are inserted directly with chosen embeddings."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.db.session import get_conn
from api.main import app
from eval.face_eval import recommend, suggestion_curve
from tests.conftest import make_photo
from workers import face_suggest, faces
from workers.ingest import scan


@pytest.fixture
def photo(db, tmp_path) -> uuid.UUID:
    make_photo(tmp_path / "p.jpg", (9, 9, 9))
    scan([tmp_path])
    with get_conn() as conn:
        return conn.execute("SELECT id FROM photos").fetchone()["id"]


def _emb(axis: int, other: int = 100, mix: float = 0.0) -> np.ndarray:
    e = np.zeros(512, np.float32)
    e[axis], e[other] = 1.0, mix
    return e / np.linalg.norm(e)


def _cluster(photo, cluster_id, embedding, name=None, n=3, hidden=False) -> list[uuid.UUID]:
    ids = [uuid.uuid4() for _ in range(n)]
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO people (cluster_id, name, hidden) VALUES (%s, %s, %s)",
            (cluster_id, name, hidden),
        )
        for i in ids:
            conn.execute(
                "INSERT INTO faces (id, photo_id, bbox, det_score, embedding, cluster_id) "
                "VALUES (%s, %s, %s, 0.9, %s, %s)",
                (i, photo, [0, 0, 50, 50], embedding, cluster_id),
            )
    return ids


def _pairs():
    return [(s["cluster_id"], s["name"]) for s in face_suggest.suggestions()]


def test_suggests_only_close_unnamed_visible_clusters(photo):
    _cluster(photo, 0, _emb(0), "Rohan")
    _cluster(photo, 1, _emb(0, mix=0.5))
    _cluster(photo, 2, _emb(1))  # a stranger
    _cluster(photo, 3, _emb(0), hidden=True)
    assert _pairs() == [(1, "Rohan")]


def test_no_is_remembered_across_renumbering_and_the_next_best_is_offered(photo):
    _cluster(photo, 0, _emb(0), "Rohan")
    _cluster(photo, 1, _emb(0, 1, 0.9), "Priya")
    ids = _cluster(photo, 2, _emb(0, mix=0.2))
    face_suggest.reject(2, 0, ids[0], "Rohan")
    assert _pairs() == [(2, "Priya")]
    with get_conn() as conn:  # as re-clustering might
        conn.execute("INSERT INTO people (cluster_id) VALUES (7)")
        conn.execute("UPDATE faces SET cluster_id = 7 WHERE cluster_id = 2")
    assert _pairs() == [(7, "Priya")]


def test_api_accept_merges_and_refuses_stale_answers(photo):
    _cluster(photo, 0, _emb(0), "Rohan")
    _cluster(photo, 1, _emb(0, mix=0.3))
    client = TestClient(app)
    (s,) = client.get("/api/people/suggestions").json()
    body = {
        "cluster_id": 1,
        "person_id": 0,
        "face_id": s["faces"][0],
        "name": "Rohan",
    }
    stale = body | {"name": "Priya"}
    assert client.post("/api/people/suggestions/accept", json=stale).status_code == 409
    assert client.post("/api/people/suggestions/accept", json=body).status_code == 200
    (person,) = client.get("/api/people").json()
    assert person["name"] == "Rohan" and person["n_faces"] == 6
    assert client.post("/api/people/suggestions/reject", json=body).status_code == 409


def test_recluster_never_gives_a_faceless_persons_name_to_a_new_group(photo):
    _cluster(photo, 5, _emb(0), "Rohan", n=0)
    with get_conn() as conn:
        for _ in range(8):
            conn.execute(
                "INSERT INTO faces (id, photo_id, bbox, embedding) VALUES (%s, %s, %s, %s)",
                (uuid.uuid4(), photo, [0, 0, 50, 50], _emb(1)),
            )
        for _ in range(8):
            conn.execute(
                "INSERT INTO faces (id, photo_id, bbox, embedding) VALUES (%s, %s, %s, %s)",
                (uuid.uuid4(), photo, [0, 0, 50, 50], _emb(2)),
            )
    faces.cluster_faces(min_cluster_size=3, min_samples=1)
    with get_conn() as conn:
        used = {r["cluster_id"] for r in conn.execute("SELECT cluster_id FROM faces")}
    assert used - {None} and all(c > 5 for c in used - {None})


def test_threshold_curve_and_recommendation():
    rng = np.random.default_rng(0)
    vectors, truth = {}, {}
    for p, name in enumerate("abc"):
        for i in range(12):
            v = _emb(p) + rng.normal(0, 0.01, 512).astype(np.float32)
            vectors[f"{name}{i}"] = v / np.linalg.norm(v)
            truth[f"{name}{i}"] = name
    curve = suggestion_curve(vectors, truth, [-1.0, 0.5], trials=2)
    low, mid = curve
    assert low["precision"] < 0.6  # strangers get a name when anything passes
    assert mid["precision"] == 1.0 and mid["recall"] == 1.0
    assert recommend(curve) == 0.5
