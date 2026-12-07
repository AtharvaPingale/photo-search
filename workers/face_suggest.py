""" "Is this Rohan?": suggest names for unnamed face clusters.

Each cluster is summarised by the centroid of its ArcFace embeddings. An unnamed cluster
whose centroid is close enough to a named person's is offered as that person; nothing is
merged until the user says yes. PS_FACE_SUGGEST_THRESHOLD is the cut-off, tuned on your
own labels with `python -m eval.face_eval suggest`.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from api.config import get_settings
from api.db.session import Conn, get_conn
from api.db.util import vec


class SuggestionStale(Exception):
    """The clusters changed since the suggestion was shown."""


def centroid(vectors: np.ndarray) -> np.ndarray:
    c = vectors.mean(axis=0) if vectors.ndim == 2 else vectors
    return c / (np.linalg.norm(c) or 1.0)


def _clusters(conn: Conn) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT pe.cluster_id, pe.name, count(*) AS n_faces, avg(f.embedding) AS mean, "
        "(array_agg(f.id ORDER BY f.det_score DESC, f.id))[1:4] AS sample "
        "FROM people pe JOIN faces f ON f.cluster_id = pe.cluster_id "
        "WHERE NOT pe.hidden GROUP BY pe.cluster_id ORDER BY count(*) DESC, pe.cluster_id"
    ).fetchall()


def suggestions(threshold: float | None = None, limit: int = 20) -> list[dict[str, Any]]:
    """Best named match for each unnamed cluster, biggest clusters first."""
    t = get_settings().face_suggest_threshold if threshold is None else threshold
    with get_conn() as conn:
        rows = _clusters(conn)
        # rejected for a person = at least half of the cluster's faces were said not to be them
        rejected = {
            (r["cluster_id"], r["person_id"])
            for r in conn.execute(
                "SELECT f.cluster_id, r.person_id FROM faces f "
                "JOIN face_suggestion_rejections r ON r.face_id = f.id "
                "WHERE f.cluster_id IS NOT NULL GROUP BY f.cluster_id, r.person_id "
                "HAVING 2 * count(*) >= "
                "(SELECT count(*) FROM faces x WHERE x.cluster_id = f.cluster_id)"
            )
        }
    named = [r for r in rows if r["name"]]
    if not named:
        return []
    M = np.stack([centroid(vec(r["mean"])) for r in named])
    out: list[dict[str, Any]] = []
    for r in rows:
        if r["name"]:
            continue
        sims = M @ centroid(vec(r["mean"]))
        for i in np.argsort(-sims):
            person = named[int(i)]
            if sims[i] < t:
                break
            if (r["cluster_id"], person["cluster_id"]) in rejected:
                continue
            out.append(
                {
                    "cluster_id": r["cluster_id"],
                    "n_faces": r["n_faces"],
                    "faces": r["sample"],
                    "person_id": person["cluster_id"],
                    "name": person["name"],
                    "person_faces": person["sample"],
                    "similarity": round(float(sims[i]), 3),
                }
            )
            break
        if len(out) >= limit:
            break
    return out


def _check(conn: Conn, cluster_id: int, person_id: int, face_id: uuid.UUID, name: str) -> None:
    """Re-clustering can renumber things under an open page; never act on a different group."""
    ok = conn.execute(
        "SELECT 1 FROM faces f JOIN people u ON u.cluster_id = f.cluster_id "
        "JOIN people n ON n.cluster_id = %s "
        "WHERE f.id = %s AND f.cluster_id = %s AND u.name IS NULL AND n.name = %s",
        (person_id, face_id, cluster_id, name),
    ).fetchone()
    if not ok:
        raise SuggestionStale("these groups changed since you loaded them; reload and try again")


def accept(cluster_id: int, person_id: int, face_id: uuid.UUID, name: str) -> int:
    from workers.faces import merge_clusters

    with get_conn() as conn:
        _check(conn, cluster_id, person_id, face_id, name)
    return merge_clusters([cluster_id], person_id)


def reject(cluster_id: int, person_id: int, face_id: uuid.UUID, name: str) -> None:
    with get_conn() as conn:
        _check(conn, cluster_id, person_id, face_id, name)
        conn.execute(
            "INSERT INTO face_suggestion_rejections (face_id, person_id) "
            "SELECT id, %s FROM faces WHERE cluster_id = %s ON CONFLICT DO NOTHING",
            (person_id, cluster_id),
        )
        conn.commit()
