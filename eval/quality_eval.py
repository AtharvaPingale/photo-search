"""Does a learned quality score pick the best shot in a burst better than plain sharpness?

    uv run python -m eval.quality_eval run

Ground truth is the "best shot" labels from Organize -> Label best shots. Every method
is scored by top-1: did it pick the photo you picked? Learned models are cross-validated
(10 folds, repeated over 5 seeds), so each group is judged by a model that never saw it.

Sharpness is the incumbent: it is what `find_bursts` uses today. A learned model only earns
the right to replace it if it wins more groups than it loses. With a few dozen groups that
is a weak test, which is why the report prints the win/loss counts and a sign-test p-value
instead of a verdict. The embed_scale rows are a sweep on the same labels, so picking the best
row is optimistic; confirm a chosen setting on groups labelled afterwards.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

import numpy as np

from api.ml.registry import get_image_model_spec
from eval.tracking import REPORTS_DIR, git_commit, mlflow_run
from workers import quality
from workers.quality import LabelledSet

SEEDS = 5
EMBED_SCALES = (0.05, 0.1, 0.2)


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


def baseline_hits(sets: list[LabelledSet]) -> dict[str, np.ndarray]:
    return {
        "sharpness (current)": np.array([float(np.argmax(s.sharpness) == s.best) for s in sets]),
        "least clipped exposure": np.array(
            [float(np.argmin(s.base[:, 1]) == s.best) for s in sets]
        ),
    }


def cv_hits(
    sets: list[LabelledSet], use_embedding: bool, model: str, embed_scale: float
) -> np.ndarray:
    runs = [
        quality.cross_val_top1(sets, use_embedding, model, seed=seed, embed_scale=embed_scale)
        for seed in range(SEEDS)
    ]
    return np.mean(np.array(runs, dtype=float), axis=0)


def sign_test_p(wins: int, losses: int) -> float | None:
    if wins + losses == 0:
        return None
    from scipy.stats import binomtest

    return float(binomtest(wins, wins + losses, 0.5).pvalue)


def run(mlflow: bool = True) -> dict[str, Any]:
    model = get_image_model_spec().name
    sets = quality.load_sets(model)
    if len(sets) < quality.MIN_SETS_TO_TRAIN:
        raise SystemExit(
            f"{len(sets)} usable labelled groups, need {quality.MIN_SETS_TO_TRAIN}+. "
            "Label some, and run `photo-search quality backfill` for photos missing exposure."
        )
    embed_sets = [s for s in sets if s.embed is not None]
    methods: dict[str, tuple[np.ndarray, list[LabelledSet]]] = {}
    for name, h in baseline_hits(sets).items():
        methods[name] = (h, sets)
    methods["learned: sharpness + exposure"] = (cv_hits(sets, False, model, 1.0), sets)
    for sc in EMBED_SCALES:
        methods[f"learned: + embedding (embed_scale {sc})"] = (
            cv_hits(embed_sets, True, model, sc),
            embed_sets,
        )

    sharp = methods["sharpness (current)"][0]
    sharp_by_set = {s.label_set: sharp[i] for i, s in enumerate(sets)}
    chance = float(np.mean([1 / len(s.photo_ids) for s in sets]))
    rows = []
    for name, (h, ss) in methods.items():
        n = len(ss)
        acc = float(np.mean(h))
        lo, hi = wilson(float(np.sum(h)), n)
        base = np.array([sharp_by_set[s.label_set] for s in ss])
        wins = int(np.sum((h > 0.5) & (base < 0.5)))
        losses = int(np.sum((h < 0.5) & (base > 0.5)))
        rows.append(
            {
                "method": name, "n_groups": n, "top1": round(acc, 3), "ci95": [round(lo, 3), round(hi, 3)],
                "wins_vs_sharpness": wins, "losses_vs_sharpness": losses,
                "sign_test_p": sign_test_p(wins, losses) if name != "sharpness (current)" else None,
            }
        )  # fmt: skip
    out = {
        "created": datetime.now(UTC).isoformat(), "commit": git_commit(), "image_model": model,
        "groups": len(sets), "group_size_mean": round(float(np.mean([len(s.photo_ids) for s in sets])), 2),
        "chance_top1": round(chance, 3), "cv": f"10-fold x {SEEDS} seeds", "rows": rows,
    }  # fmt: skip
    with mlflow_run("quality", "burst_best", enabled=mlflow) as r:
        r.log_metrics({f"top1_{i}": row["top1"] for i, row in enumerate(rows)})
        out["mlflow_run_id"] = r.run_id
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}_quality"
    (REPORTS_DIR / f"{stamp}.json").write_text(json.dumps(out, indent=2) + "\n")
    (REPORTS_DIR / f"{stamp}.md").write_text(to_markdown(out))
    return out


def to_markdown(o: dict[str, Any]) -> str:
    lines = [
        f"# Burst best-shot selection ({o['groups']} labelled groups, mean size {o['group_size_mean']}, "
        f"chance {o['chance_top1']:.0%})",
        "",
        f"commit `{o['commit']}`, image model `{o['image_model']}`, learned rows cross-validated ({o['cv']}).",
        "",
        "| method | top-1 | 95% CI | wins / losses vs sharpness | sign-test p |",
        "|---|---:|---|---:|---:|",
    ]
    for r in o["rows"]:
        wl = (
            "-"
            if r["sign_test_p"] is None and r["method"].startswith("sharpness")
            else (f"{r['wins_vs_sharpness']} / {r['losses_vs_sharpness']}")
        )
        p = "-" if r["sign_test_p"] is None else f"{r['sign_test_p']:.3f}"
        lines.append(
            f"| {r['method']} | {r['top1']:.3f} | {r['ci95'][0]:.2f}-{r['ci95'][1]:.2f} | {wl} | {p} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    out = run(not a.no_mlflow)
    print(to_markdown(out))


if __name__ == "__main__":
    main()
