"""Photo quality: exposure measurement, a learned "which is the better shot?" model, scoring.

The model is Bradley-Terry: for every labelled group (burst) the winner is compared with
each loser, and a logistic regression on the *difference* of their feature vectors learns
weights `w` so that `w . x` ranks winners above losers. Features are log-sharpness, the
clipped-exposure fraction and, optionally, the image embedding.

Because it only ever sees within-group contrasts, the score is trustworthy for choosing
between near-identical shots. It has not been shown to be comparable *across* unrelated
photos, so don't build a library-wide "quality > x" filter on it without evaluating that.

`quality_eval` decides whether any of this beats plain sharpness before it's used to pick
bursts. The head lives in DATA_DIR/quality_head.json (derived data, rebuilt by `train`).
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from api.config import get_settings
from api.db.session import get_conn
from api.db.util import vec
from api.paths import resolve

BASE_FEATURES = ["log_sharpness", "exposure_clip"]
MIN_SETS_TO_TRAIN = 20
# The embedding has hundreds of columns against a few dozen labelled pairs, so left alone it
# overfits and drowns the two informative base features. Shrinking its (standardised) columns
# is an L2 penalty on them that is 1/embed_scale^2 times heavier than on the base features.
EMBED_SCALE = 0.1


def head_path() -> Path:
    return get_settings().data_dir / "quality_head.json"


def base_features(sharpness: float | None, exposure_clip: float | None) -> list[float]:
    return [float(np.log1p(max(sharpness or 0.0, 0.0))), float(exposure_clip or 0.0)]


# ------------------------------------------------------------------ exposure backfill


def backfill_exposure(limit: int | None = None, progress: Any = None) -> dict[str, int]:
    """Compute exposure_clip from the stored thumbnail for photos ingested before it existed."""
    from PIL import Image

    from workers.media import exposure_clip

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, thumb_path FROM photos WHERE exposure_clip IS NULL AND thumb_path IS NOT NULL "
            "AND error IS NULL ORDER BY id LIMIT %s",
            (limit,),
        ).fetchall()
    done = missing = 0
    for i, r in enumerate(rows):
        tp = resolve(r["thumb_path"])
        if tp is None or not tp.exists():
            missing += 1
            continue
        with Image.open(tp) as im:
            val = exposure_clip(im)
        with get_conn() as conn:
            conn.execute("UPDATE photos SET exposure_clip = %s WHERE id = %s", (val, r["id"]))
            conn.commit()
        done += 1
        if progress and i % 200 == 0:
            progress("exposure", i, len(rows))
    return {"computed": done, "missing_thumbnail": missing}


# ------------------------------------------------------------------ labelled sets


@dataclass
class LabelledSet:
    label_set: uuid.UUID
    photo_ids: list[uuid.UUID]
    best: int  # index into photo_ids
    base: np.ndarray  # (n, len(BASE_FEATURES))
    embed: np.ndarray | None  # (n, dim) or None when any member lacks an embedding
    sharpness: np.ndarray  # raw, for the baseline


def load_sets(model: str) -> list[LabelledSet]:
    """Labelled groups with all their features. Groups that lost a member (photo deleted)
    or that lack an exposure value are dropped rather than guessed at."""
    with get_conn() as conn:
        rows = conn.execute(
            # a trashed photo has no row in `photos`; its features are on the label
            "SELECT q.label_set, q.photo_id, q.is_best, "
            "coalesce(p.sharpness, q.sharpness) AS sharpness, "
            "coalesce(p.exposure_clip, q.exposure_clip) AS exposure_clip, "
            "coalesce(e.embedding, CASE WHEN q.embed_model = %s THEN q.embedding END) AS embedding "
            "FROM quality_labels q LEFT JOIN photos p ON p.id = q.photo_id "
            "LEFT JOIN image_embeddings e ON e.photo_id = q.photo_id AND e.model = %s "
            "ORDER BY q.label_set, q.photo_id",
            (model, model),
        ).fetchall()
    by_set: dict[uuid.UUID, list[dict]] = defaultdict(list)
    for r in rows:
        by_set[r["label_set"]].append(r)
    out: list[LabelledSet] = []
    for ls, members in by_set.items():
        if len(members) < 2 or sum(m["is_best"] for m in members) != 1:
            continue
        if any(m["sharpness"] is None or m["exposure_clip"] is None for m in members):
            continue
        embed = None
        if all(m["embedding"] is not None for m in members):
            embed = np.stack([vec(m["embedding"]) for m in members])
        out.append(
            LabelledSet(
                label_set=ls,
                photo_ids=[m["photo_id"] for m in members],
                best=next(i for i, m in enumerate(members) if m["is_best"]),
                base=np.array([base_features(m["sharpness"], m["exposure_clip"]) for m in members]),
                embed=embed,
                sharpness=np.array([m["sharpness"] for m in members]),
            )
        )
    return out


def design(s: LabelledSet, use_embedding: bool) -> np.ndarray:
    return np.hstack([s.base, s.embed]) if use_embedding and s.embed is not None else s.base


# ------------------------------------------------------------------ the model


@dataclass
class Head:
    w: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    use_embedding: bool
    model: str
    embed_scale: float = EMBED_SCALE

    def score(self, X: np.ndarray) -> np.ndarray:
        return _standardise(X, self.mean, self.std, self.embed_scale) @ self.w


def _standardise(
    X: np.ndarray, mean: np.ndarray, std: np.ndarray, embed_scale: float
) -> np.ndarray:
    Z = (X - mean) / std
    Z[..., len(BASE_FEATURES) :] *= embed_scale
    return Z


def fit(
    sets: list[LabelledSet],
    use_embedding: bool,
    model: str,
    C: float = 0.1,
    embed_scale: float = EMBED_SCALE,
) -> Head:
    from sklearn.linear_model import LogisticRegression

    sets = [s for s in sets if not use_embedding or s.embed is not None]
    Xs = [design(s, use_embedding) for s in sets]
    allx = np.vstack(Xs)
    mean, std = allx.mean(0), allx.std(0)
    std[std < 1e-8] = 1.0
    diffs = []
    for s, X in zip(sets, Xs, strict=True):
        Z = _standardise(X, mean, std, embed_scale)
        diffs += [Z[s.best] - Z[j] for j in range(len(Z)) if j != s.best]
    D = np.array(diffs)
    clf = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    clf.fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
    return Head(clf.coef_[0], mean, std, use_embedding, model, embed_scale)


def top1(head: Head, sets: list[LabelledSet]) -> list[bool]:
    return [int(np.argmax(head.score(design(s, head.use_embedding)))) == s.best for s in sets]


def cross_val_top1(
    sets: list[LabelledSet],
    use_embedding: bool,
    model: str,
    folds: int = 10,
    seed: int = 0,
    C: float = 0.1,
    embed_scale: float = EMBED_SCALE,
) -> list[bool]:
    """Held-out top-1 per set: every set is judged by a model that never saw it."""
    sets = [s for s in sets if not use_embedding or s.embed is not None]
    order = np.random.default_rng(seed).permutation(len(sets))
    k = max(2, min(folds, len(sets)))
    hits = [False] * len(sets)
    for f in range(k):
        test_idx = [int(i) for j, i in enumerate(order) if j % k == f]
        train = [sets[i] for i in order if int(i) not in test_idx]
        head = fit(train, use_embedding, model, C, embed_scale)
        for i in test_idx:
            hits[i] = top1(head, [sets[i]])[0]
    return hits


# ------------------------------------------------------------------ train / score


def train(
    use_embedding: bool = True, C: float = 0.1, embed_scale: float = EMBED_SCALE
) -> dict[str, Any]:
    from api.ml.registry import get_image_model_spec

    model = get_image_model_spec().name
    sets = load_sets(model)
    if len(sets) < MIN_SETS_TO_TRAIN:
        raise ValueError(
            f"{len(sets)} usable labelled groups; need at least {MIN_SETS_TO_TRAIN}. "
            "Label more in Organize -> Label best shots (and run `photo-search quality backfill`)."
        )
    cv = cross_val_top1(sets, use_embedding, model, C=C, embed_scale=embed_scale)
    head = fit(sets, use_embedding, model, C, embed_scale)
    info = {
        "model": model,
        "use_embedding": use_embedding,
        "C": C,
        "embed_scale": embed_scale,
        "n_sets": len(sets),
        "cv_top1": float(np.mean(cv)),
        "trained_at": datetime.now(UTC).isoformat(),
        "w": head.w.tolist(),
        "mean": head.mean.tolist(),
        "std": head.std.tolist(),
    }
    head_path().parent.mkdir(parents=True, exist_ok=True)
    head_path().write_text(json.dumps(info))
    return {k: v for k, v in info.items() if k not in ("w", "mean", "std")}


def load_head() -> Head | None:
    p = head_path()
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return Head(
        np.array(d["w"]),
        np.array(d["mean"]),
        np.array(d["std"]),
        d["use_embedding"],
        d["model"],
        d["embed_scale"],
    )


def score_pending(batch: int = 2000, rescore: bool = False) -> dict[str, int]:
    """Write `photos.quality`. By default only photos the current model hasn't scored;
    `rescore=True` redoes everything (needed after retraining the head)."""
    head = load_head()
    if head is None:
        raise ValueError("no trained head; run `photo-search quality train`")
    todo = "" if rescore else "AND (p.quality IS NULL OR p.quality_model IS DISTINCT FROM %(m)s)"
    scored = 0
    last = uuid.UUID(int=0)
    while True:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT p.id, p.sharpness, p.exposure_clip, e.embedding FROM photos p "
                "JOIN image_embeddings e ON e.photo_id = p.id AND e.model = %(m)s "
                f"WHERE p.sharpness IS NOT NULL AND p.exposure_clip IS NOT NULL AND p.id > %(last)s {todo} "
                "ORDER BY p.id LIMIT %(n)s",
                {"m": head.model, "n": batch, "last": last},
            ).fetchall()
            if not rows:
                break
            X = np.array(
                [
                    base_features(r["sharpness"], r["exposure_clip"])
                    + (vec(r["embedding"]).tolist() if head.use_embedding else [])
                    for r in rows
                ]
            )
            s = head.score(X)
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE photos SET quality = %s, quality_model = %s WHERE id = %s",
                    [(float(v), head.model, r["id"]) for v, r in zip(s, rows, strict=True)],
                )
            conn.commit()
        last = rows[-1]["id"]
        scored += len(rows)
    return {"scored": scored}
