"""Offline recommender evaluation and its CI gate.

    python -m kagami.recsys.evaluate run     # DVC stage `evaluate_recs`: trains on a split, writes metrics/recs.json
    python -m kagami.recsys.evaluate check   # fails if metrics are stale, below threshold, regressed or not
                                             # better than popularity
    python -m kagami.recsys.evaluate tune    # small grid on a validation split carved from the training data

Split: for every user with at least `min_liked` liked shows (score >= `like_threshold`), `test_frac` of the liked
shows are held out; everything else trains the model. Each test user gets the top-k shows they haven't got on
their training list, scored against the held-out likes. Popularity (most-listed shows) is the baseline ALS has
to beat; it is what every recommender degrades to without personalisation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kagami.config import settings
from kagami.evaluate import ndcg_at_k, stage_failures
from kagami.recsys.als import AlsParams, Interactions, fit

log = logging.getLogger("kagami.recsys.evaluate")

THRESHOLDS = Path("evals/recs_thresholds.yaml")
BASELINE = Path("evals/recs_baseline.json")
METRICS = Path("metrics/recs.json")
REPORT = Path("evals/reports/recs.md")
PARAMS = Path("params.yaml")
K = 20


@dataclass
class SplitConfig:
    like_threshold: int = 8
    test_frac: float = 0.2
    min_liked: int = 5
    max_test_users: int = 20_000
    seed: int = 0


def split(df: pd.DataFrame, cfg: SplitConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test): test holds `test_frac` of each eligible user's liked shows, at least one."""
    rng = np.random.default_rng(cfg.seed)
    liked = df[df["rating"] >= cfg.like_threshold]
    n_liked = liked.groupby("user_id").size()
    users = n_liked.index[n_liked >= cfg.min_liked].to_numpy()
    users = np.sort(rng.choice(users, size=min(cfg.max_test_users, len(users)), replace=False))
    cand = liked[liked["user_id"].isin(users)]
    r = pd.Series(rng.random(len(cand)), index=cand.index)
    rank = r.groupby(cand["user_id"]).rank(method="first")
    n_test = np.maximum(1, np.floor(cand["user_id"].map(n_liked) * cfg.test_frac)).astype(int)
    test_idx = cand.index[rank <= n_test]
    return df.drop(index=test_idx), df.loc[test_idx]


def ranking_metrics(scores: np.ndarray, train_rows, test_items: list[np.ndarray], k: int = K) -> dict:
    """scores: test users x shows. train_rows: CSR rows of those users (masked out). test_items: column ids."""
    scores = scores.copy()
    for row, (lo, hi) in enumerate(itertools.pairwise(train_rows.indptr)):
        scores[row, train_rows.indices[lo:hi]] = -np.inf
    n = min(k, scores.shape[1])  # metric names keep k; tiny catalogues just rank everything
    top = np.argpartition(-scores, n - 1, axis=1)[:, :n]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, 1), axis=1), 1)
    recall, ndcg, hit = [], [], []
    for row, items in enumerate(test_items):
        rel = np.isin(top[row], items).astype(float)
        recall.append(rel.sum() / min(k, len(items)))
        ndcg.append(ndcg_at_k(rel, len(items), k))
        hit.append(float(rel.any()))
    return {
        f"recall_at_{k}": round(float(np.mean(recall)), 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcg)), 4),
        f"hit_rate_at_{k}": round(float(np.mean(hit)), 4),
        f"coverage_at_{k}": round(len(np.unique(top)) / scores.shape[1], 4),
    }


def evaluate(df: pd.DataFrame, p: AlsParams, cfg: SplitConfig) -> dict:
    train, test = split(df, cfg)
    anime_ids = np.unique(df["anime_id"].to_numpy())
    inter = Interactions.from_ratings(train, p.weighting, anime_ids)
    user_f, item_f = fit(inter.matrix, p)
    test_users = np.unique(test["user_id"].to_numpy())
    rows = np.searchsorted(inter.user_ids, test_users)
    by_user = test.groupby("user_id")["anime_id"].apply(lambda s: np.searchsorted(anime_ids, s.to_numpy()))
    test_items = [by_user[u] for u in test_users]
    train_rows = inter.matrix[rows]
    popularity = np.diff(inter.matrix.tocsc().indptr).astype(np.float32)
    return {
        "als": ranking_metrics(user_f[rows] @ item_f.T, train_rows, test_items),
        "popularity": ranking_metrics(np.tile(popularity, (len(rows), 1)), train_rows, test_items),
        "provenance": {
            "n_ratings": len(df),
            "n_users": int(df["user_id"].nunique()),
            "n_shows": len(anime_ids),
            "n_test_users": len(test_users),
            "n_test_items": len(test),
        },
    }


def run(df: pd.DataFrame, p: AlsParams, cfg: SplitConfig, catalogue_size: int | None = None) -> dict:
    metrics = evaluate(df, p, cfg)
    metrics["params"] = asdict(p)
    metrics["split"] = asdict(cfg)
    if catalogue_size:
        # shows nobody rated can't be recommended by ALS at all: the cold-start gap M5's content tower closes
        metrics["provenance"]["catalogue_reachable"] = round(metrics["provenance"]["n_shows"] / catalogue_size, 4)
    return metrics


def gated(metrics: dict) -> dict[str, float]:
    flat = {f"{m}.{k}": v for m in ("als", "popularity") for k, v in metrics[m].items()}
    pop = metrics["popularity"][f"ndcg_at_{K}"]
    flat[f"lift.ndcg_at_{K}"] = round(metrics["als"][f"ndcg_at_{K}"] / pop, 3) if pop else math.inf
    return flat


RECS_STAGES = ("ingest_ratings", "build_interactions", "train_als", "evaluate_recs")


def _flat(params: dict, prefix: str = "") -> dict:
    """{"als": {"factors": 64}} and {"als.factors": 64} (both appear in dvc.lock) -> {"als.factors": 64}."""
    out = {}
    for key, value in params.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def params_failures(
    metrics: dict,
    params_file: Path = PARAMS,
    lock: Path = Path("dvc.lock"),
    sections: dict[str, tuple[str, ...]] | None = None,
    stages: tuple[str, ...] = RECS_STAGES,
) -> list[str]:
    """The metrics, the served models and the ratings they used must all come from params.yaml as it is now.
    `sections` maps a params.yaml section to where the metrics record the values it was run with."""
    sections = sections or {"als": ("params",), "recs_eval": ("split",)}
    configured = yaml.safe_load(params_file.read_text()) or {}
    failures = []
    for section, path in sections.items():
        want, used = configured.get(section, {}), metrics
        for key in path:
            used = used.get(key, {})
        if {k: v for k, v in used.items() if k in want} != want:
            failures.append(f"metrics were computed with {section} {used} but params.yaml has {want}")
    current = _flat(configured)
    recorded_stages = yaml.safe_load(lock.read_text()).get("stages", {}) if lock.exists() else {}
    for stage in stages:
        recorded = _flat(recorded_stages.get(stage, {}).get("params", {}).get("params.yaml", {}))
        stale = {k: v for k, v in recorded.items() if current.get(k) != v}
        if stale:
            failures.append(f"`{stage}` ran with {stale}, which params.yaml no longer has: run `dvc repro`")
    return failures


def check(metrics: dict, thresholds: dict, baseline: dict | None, provenance_failures: list[str]) -> list[str]:
    failures = list(provenance_failures)
    flat = gated(metrics)
    for name, minimum in thresholds["minimum"].items():
        value = flat.get(name)
        if value is None or not math.isfinite(value):
            failures.append(f"{name} is missing or not a number ({value})")
        elif value < minimum:
            failures.append(f"{name} = {value} is below the threshold {minimum}")
    if baseline:
        tol = thresholds["regression_tolerance"]
        old_flat = gated(baseline)
        for name in thresholds["minimum"]:
            if not name.startswith("als."):
                continue
            old, value = old_flat.get(name), flat.get(name)
            if old is not None and value is not None and round(old - value, 9) > tol:
                failures.append(f"{name} regressed: {value} vs baseline {old} (tolerance {tol})")
    return failures


def lock_failures(metrics_path: Path = METRICS, lock: Path = Path("dvc.lock")) -> list[str]:
    return stage_failures(
        "evaluate_recs",
        metrics_path,
        upstream={"data/processed/interactions.parquet": "build_interactions"},
        code=["kagami/recsys/evaluate.py", "kagami/recsys/als.py"],
        lock=lock,
    )


def report(metrics: dict, baseline: dict | None, failures: list[str]) -> str:
    flat, base = gated(metrics), gated(baseline) if baseline else {}
    pv = metrics["provenance"]
    lines = ["## Kagami recommender eval", "", "| Metric | ALS | Popularity | ALS baseline |", "|---|---|---|---|"]
    for m in metrics["als"]:
        lines.append(f"| `{m}` | {metrics['als'][m]} | {metrics['popularity'][m]} | {base.get('als.' + m, '–')} |")
    lines += [
        "",
        f"ALS nDCG@{K} is **{flat[f'lift.ndcg_at_{K}']}×** popularity. {pv['n_ratings']:,} ratings, "
        f"{pv['n_users']:,} users, {pv['n_shows']} shows ({pv.get('catalogue_reachable', '–')} of the catalogue), "
        f"{pv['n_test_users']:,} test users. Params: `{metrics['params']}`.",
        "",
        "**Gate: " + ("FAILED**" if failures else "passed**"),
    ] + [f"- {f}" for f in failures]
    return "\n".join(lines) + "\n"


def log_run(name: str, params: dict, metrics: dict[str, float], tags: dict | None = None) -> None:
    """Record an eval or tuning run in MLflow when it is installed (it isn't in CI)."""
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("kagami-recs")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k.replace("@", "_"): v for k, v in metrics.items() if math.isfinite(v)})
        mlflow.set_tags(tags or {})


def tune(df: pd.DataFrame, base: AlsParams, cfg: SplitConfig, grid: dict[str, list]) -> pd.DataFrame:
    """Grid search on a validation split of the training data, so the test split stays unseen."""
    train, _ = split(df, cfg)
    val_cfg = replace(cfg, seed=cfg.seed + 1)
    rows = []
    for values in itertools.product(*grid.values()):
        p = replace(base, **dict(zip(grid, values, strict=True)))
        m = evaluate(train, p, val_cfg)["als"]
        rows.append({**dict(zip(grid, values, strict=True)), **m})
        log_run("tune", {**asdict(p), **asdict(val_cfg)}, m, {"split": "validation"})
        log.info("%s", rows[-1])
    return pd.DataFrame(rows).sort_values(f"ndcg_at_{K}", ascending=False)


def _params() -> tuple[AlsParams, SplitConfig]:
    cfg = yaml.safe_load(PARAMS.read_text())
    return AlsParams(**cfg.get("als", {})), SplitConfig(**cfg.get("recs_eval", {}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--update-baseline", action="store_true")
    sub.add_parser("check")
    t = sub.add_parser("tune")
    t.add_argument("--grid", default='{"factors": [32, 64, 128], "alpha": [2, 10, 40], "weighting": ["rating"]}')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.cmd in ("run", "tune"):
        p, cfg = _params()
        df = pd.read_parquet(settings.processed_dir / "interactions.parquet")
        if args.cmd == "tune":
            print(tune(df, p, cfg, json.loads(args.grid)).to_markdown(index=False))
            return
        n_catalogue = len(pd.read_parquet(settings.processed_dir / "anime.parquet", columns=["anime_id"]))
        metrics = run(df, p, cfg, n_catalogue)
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
        if args.update_baseline:
            BASELINE.write_text(json.dumps(metrics, indent=2) + "\n")
        log_run("evaluate", {**asdict(p), **asdict(cfg)}, gated(metrics), {"split": "test", **metrics["provenance"]})
        log.info("metrics: %s", gated(metrics))
    else:
        metrics = json.loads(METRICS.read_text())
        baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else None
        thresholds = yaml.safe_load(THRESHOLDS.read_text())
        failures = check(metrics, thresholds, baseline, lock_failures() + params_failures(metrics))
        text = report(metrics, baseline, failures)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text)
        print(text)
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
