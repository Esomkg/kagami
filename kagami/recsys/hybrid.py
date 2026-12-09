"""Hybrid recommender: ALS and two-tower candidates re-ranked by a LightGBM ranker, plus its offline eval and gate.

    python -m kagami.recsys.hybrid run     # DVC stage `train_ranker`: -> data/models/ranker, metrics/hybrid.json
    python -m kagami.recsys.hybrid check   # CI gate on the committed metrics

Eval protocol (one split, everything retrained on it):
- `cold_frac` of the rated shows are "cold": all their ratings are removed from training, as for a new release.
  Catalogue shows nobody rated join the cold pool as distractors (they are never targets), as they do when serving.
- Test users (the M4 split) and a disjoint set of `ranker_users` each have `test_frac` of their likes held out.
- ALS and the two-tower model train on what remains; the ranker learns from the ranker users' held-out likes.
- warm: rank every warm show for each test user against their held-out warm likes (popularity, ALS, two-tower, hybrid)
- cold: rank only the cold shows against each test user's cold likes. ALS cannot score them at all; the baseline is
  AniList popularity, which a new show has from day one.
- mixed: rank everything against warm and cold likes together. Cold shows look obscure to every model (no list
  popularity, no co-occurrence), so on their own they never reach a top 20; the served ranking reserves
  `cold_slots` positions (5th, 10th, ...) for the best cold shows, and this view measures what that costs or gains.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from kagami.config import settings
from kagami.evaluate import _lock_md5s, stage_failures
from kagami.recsys.als import AlsModel, AlsParams, fit, weights
from kagami.recsys.content import ContentFeatures
from kagami.recsys.evaluate import K, SplitConfig, params_failures, ranking_metrics, split
from kagami.recsys.two_tower import TwoTowerModel, TwoTowerParams, interactions, train

log = logging.getLogger("kagami.recsys.hybrid")

THRESHOLDS = Path("evals/hybrid_thresholds.yaml")
BASELINE = Path("evals/hybrid_baseline.json")
METRICS = Path("metrics/hybrid.json")
REPORT = Path("evals/reports/hybrid.md")
PARAMS = Path("params.yaml")
FEATURES = [
    "als_score",
    "als_rank",
    "tt_score",
    "tt_rank",
    "list_popularity",
    "anilist_popularity",
    "anilist_score",
    "year",
    "genre_affinity",
    "user_items",
]
HYBRID_STAGES = ("content_features", "train_two_tower", "train_ranker")


@dataclass
class RankerParams:
    candidates: int = 50
    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 50
    ranker_users: int = 20_000
    cold_frac: float = 0.1
    cold_slots: int = 2
    seed: int = 0


@dataclass
class ItemStats:
    """Per-show features the ranker sees, in catalogue order."""

    list_popularity: np.ndarray  # log1p(users with the show on their list)
    anilist_popularity: np.ndarray  # standardised log AniList popularity, known even for unrated shows
    anilist_score: np.ndarray
    year: np.ndarray
    genres: np.ndarray  # shows x genres, unit rows

    @classmethod
    def build(cls, features: ContentFeatures, list_counts: np.ndarray) -> ItemStats:
        cols = features.manifest["meta_columns"]
        meta = features.block("meta")
        genres = meta[:, [i for i, c in enumerate(cols) if c.startswith("genre:")]]
        norms = np.maximum(np.linalg.norm(genres, axis=1, keepdims=True), 1e-9)
        return cls(
            np.log1p(list_counts).astype(np.float32),
            meta[:, cols.index("log_popularity")],
            meta[:, cols.index("score")],
            meta[:, cols.index("year")],
            (genres / norms).astype(np.float32),
        )


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1 = best per row; NaN scores get NaN ranks."""
    filled = np.where(np.isnan(scores), -np.inf, scores)
    ranks = np.empty_like(scores)
    np.put_along_axis(ranks, np.argsort(-filled, axis=1), np.arange(1, scores.shape[1] + 1, dtype=scores.dtype), 1)
    return np.where(np.isnan(scores), np.nan, ranks)


def _top(scores: np.ndarray, n: int) -> np.ndarray:
    filled = np.where(np.isfinite(scores), scores, -np.inf)
    n = min(n, scores.shape[1])
    return np.argpartition(-filled, n - 1, axis=1)[:, :n]


def candidate_features(
    als: np.ndarray, tt: np.ndarray, inputs: sparse.csr_matrix, stats: ItemStats, n: int, allowed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, cols, X): the top-n ALS and top-n two-tower shows per user that are `allowed` and not on their list.
    als is NaN where ALS doesn't know a show."""
    seen = inputs.toarray() > 0
    blocked = seen | ~allowed[None, :]
    als, tt = np.where(blocked, np.nan, als), np.where(blocked, np.nan, tt)
    cand = np.zeros(als.shape, bool)
    for scores in (als, tt):
        top = _top(scores, n)
        ok = np.isfinite(np.take_along_axis(scores, top, 1))
        np.put_along_axis(cand, top, ok | np.take_along_axis(cand, top, 1), 1)
    rows, cols = np.nonzero(cand)
    profile = np.asarray(inputs @ stats.genres)
    profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-9)
    n_items = np.log1p(np.diff(inputs.indptr)).astype(np.float32)
    als_rank, tt_rank = _ranks(als), _ranks(tt)
    x = np.column_stack(
        [
            als[rows, cols],
            als_rank[rows, cols],
            tt[rows, cols],
            tt_rank[rows, cols],
            stats.list_popularity[cols],
            stats.anilist_popularity[cols],
            stats.anilist_score[cols],
            stats.year[cols],
            np.einsum("ij,ij->i", profile[rows], stats.genres[cols]),
            n_items[rows],
        ]
    ).astype(np.float32)
    return rows, cols, x


def score_matrix(rows, cols, pred, tt: np.ndarray) -> np.ndarray:
    """Ranker scores for candidates; everything else after them, in two-tower order."""
    out = tt.astype(np.float32) - 1e4
    out[rows, cols] = pred
    return out


def hybrid_scores(booster, als, tt, inputs, stats: ItemStats, n: int, allowed: np.ndarray) -> np.ndarray:
    r, c, x = candidate_features(als, tt, inputs, stats, n, allowed)
    return score_matrix(r, c, booster.predict(x) if len(r) else np.empty(0), tt)


def slot_positions(slots: int) -> list[int]:
    return [4 + 5 * i for i in range(slots)]


def with_cold_slots(
    warm: np.ndarray, cold: np.ndarray, cold_mask: np.ndarray, slots: int, blocked: np.ndarray
) -> np.ndarray:
    """Scores whose ranking puts the best `slots` cold shows (by `cold`) at positions 5, 10, ... and the warm
    ranking (by `warm`) around them. Blocked shows (seen, excluded) score -inf."""
    n = warm.shape[1]
    blocked = np.broadcast_to(blocked, warm.shape)

    def order(scores: np.ndarray, cols: np.ndarray) -> np.ndarray:
        sub = np.where(blocked[:, cols], -np.inf, scores[:, cols])
        return cols[np.argsort(-sub, axis=1, kind="stable")]

    w_order, c_order = order(warm, np.flatnonzero(~cold_mask)), order(cold, np.flatnonzero(cold_mask))
    pos = [i for i in slot_positions(min(slots, c_order.shape[1])) if i < n]
    final = np.empty((len(warm), n), np.int64)
    final[:, pos] = c_order[:, : len(pos)]
    final[:, np.setdiff1d(np.arange(n), pos)] = np.hstack([w_order, c_order[:, len(pos) :]])
    out = np.empty(warm.shape, np.float32)
    np.put_along_axis(out, final, np.broadcast_to(-np.arange(n, dtype=np.float32), warm.shape), 1)
    out[blocked] = -np.inf
    return out


def fit_ranker(x: np.ndarray, rows: np.ndarray, labels: np.ndarray, p: RankerParams):
    import lightgbm as lgb

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=p.n_estimators,
        learning_rate=p.learning_rate,
        num_leaves=p.num_leaves,
        min_child_samples=p.min_child_samples,
        random_state=p.seed,
        verbose=-1,
    )
    ranker.fit(x, labels, group=np.bincount(rows)[np.unique(rows)], feature_name=FEATURES)
    return ranker.booster_


@dataclass
class Split:
    train: pd.DataFrame
    test: dict[str, dict[int, np.ndarray]]  # view -> user -> catalogue positions of held-out likes
    ranker: dict[int, np.ndarray]  # ranker user -> positions of held-out likes (warm and cold)
    cold: np.ndarray  # catalogue positions


def make_split(df: pd.DataFrame, ids: np.ndarray, cfg: SplitConfig, p: RankerParams) -> Split:
    rng = np.random.default_rng(p.seed)
    rated = np.unique(df["anime_id"].to_numpy())
    cold_ids = np.sort(rng.choice(rated, size=int(len(rated) * p.cold_frac), replace=False))
    train0, test = split(df, cfg)
    others = train0[~np.isin(train0["user_id"].to_numpy(), test["user_id"].unique())]
    _, ranker_test = split(others, replace(cfg, seed=cfg.seed + 1, max_test_users=p.ranker_users))
    train = train0.drop(index=ranker_test.index)
    train = train[~np.isin(train["anime_id"].to_numpy(), cold_ids)]
    cold_likes = df[np.isin(df["anime_id"].to_numpy(), cold_ids) & (df["rating"] >= cfg.like_threshold)]

    def by_user(rows: pd.DataFrame) -> dict[int, np.ndarray]:
        return {u: np.searchsorted(ids, g.to_numpy()) for u, g in rows.groupby("user_id")["anime_id"]}

    warm_test = test[~np.isin(test["anime_id"].to_numpy(), cold_ids)]
    ranker_users = ranker_test["user_id"].unique()
    ranker_rows = pd.concat([ranker_test, cold_likes[cold_likes["user_id"].isin(ranker_users)]])
    ranker_rows = ranker_rows.drop_duplicates(["user_id", "anime_id"])
    test_users = test["user_id"].unique()
    return Split(
        train,
        {"warm": by_user(warm_test), "cold": by_user(cold_likes[cold_likes["user_id"].isin(test_users)])},
        by_user(ranker_rows),
        np.searchsorted(ids, cold_ids),
    )


class Scorer:
    """ALS + two-tower scores for users of a training matrix, over the whole catalogue."""

    def __init__(self, matrix: sparse.csr_matrix, user_f, item_f, tt: TwoTowerModel):
        self.matrix, self.user_f, self.item_f, self.tt = matrix, user_f, item_f, tt
        self.unknown = np.diff(matrix.tocsc().indptr) == 0

    def __call__(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix]:
        als = self.user_f[rows] @ self.item_f.T
        als[:, self.unknown] = np.nan
        inputs = self.matrix[rows]
        return als.astype(np.float32), self.tt.scores(inputs), inputs


def evaluate(
    df: pd.DataFrame,
    features: ContentFeatures,
    als_p: AlsParams,
    tt_p: TwoTowerParams,
    cfg: SplitConfig,
    p: RankerParams,
) -> tuple[dict, object]:
    ids = features.anime_ids
    df = df[np.isin(df["anime_id"].to_numpy(), ids)]
    sp = make_split(df, ids, cfg, p)
    inter = interactions(sp.train, features, als_p.weighting)
    log.info("training ALS and two-tower on %d ratings (%d cold shows held out)", len(sp.train), len(sp.cold))
    user_f, item_f = fit(inter.matrix, als_p)
    tt_matrix = (
        inter.matrix if tt_p.weighting == als_p.weighting else interactions(sp.train, features, tt_p.weighting).matrix
    )
    scorer = Scorer(inter.matrix, user_f, item_f, train(tt_matrix, features, tt_p))
    stats = ItemStats.build(features, np.diff(inter.matrix.tocsc().indptr))
    everything = np.ones(len(ids), bool)

    def users_rows(targets: dict[int, np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        users = np.array(sorted(targets))
        users = users[np.isin(users, inter.user_ids)]
        return np.searchsorted(inter.user_ids, users), [targets[u] for u in users]

    rows_r, targets_r = users_rows(sp.ranker)
    als, tt, inputs = scorer(rows_r)
    r, c, x = candidate_features(als, tt, inputs, stats, p.candidates, everything)
    labels = np.zeros(len(r), np.int32)
    target_set = {(i, t) for i, ts in enumerate(targets_r) for t in ts}
    labels[[k for k, rc in enumerate(zip(r.tolist(), c.tolist(), strict=True)) if rc in target_set]] = 1
    log.info("ranker: %d candidates for %d users, %.3f positive", len(r), len(rows_r), labels.mean())
    booster = fit_ranker(x, r, labels, p)

    cold_mask = scorer.unknown  # the held-out cold shows plus any show nobody rated, as HybridModel.cold when serving
    warm_t, cold_t = sp.test["warm"], sp.test["cold"]
    mixed_t = {u: np.union1d(warm_t.get(u, []), cold_t.get(u, [])).astype(int) for u in {*warm_t, *cold_t}}
    rows_t, _ = users_rows(mixed_t)
    als, tt, inputs = scorer(rows_t)
    blocked = inputs.toarray() > 0
    warm_s = hybrid_scores(booster, als, tt, inputs, stats, p.candidates, ~cold_mask)
    cold_s = hybrid_scores(booster, als, tt, inputs, stats, p.candidates, cold_mask)
    users = inter.user_ids[rows_t]
    views = {
        "warm": (
            warm_t,
            ~cold_mask,
            {"popularity": stats.list_popularity, "als": als, "two_tower": tt, "hybrid": warm_s},
        ),
        "cold": (cold_t, cold_mask, {"popularity": stats.anilist_popularity, "two_tower": tt, "hybrid": cold_s}),
        "mixed": (
            mixed_t,
            everything,
            {
                "als": als,
                "hybrid": hybrid_scores(booster, als, tt, inputs, stats, p.candidates, everything),
                "hybrid_slots": with_cold_slots(warm_s, cold_s, cold_mask, p.cold_slots, blocked),
            },
        ),
    }
    metrics: dict = {}
    for view, (targets, allowed, models) in views.items():
        sel = np.flatnonzero([u in targets for u in users])
        metrics[view] = {}
        for name, scores in models.items():
            scores = np.broadcast_to(scores, (len(users), len(ids)))[sel]
            scores = np.where(allowed[None, :] & ~np.isnan(scores), scores, -np.inf)
            metrics[view][name] = ranking_metrics(scores, inputs[sel], [targets[u] for u in users[sel]])
        metrics[view]["n_users"] = len(sel)
    importance = booster.feature_importance("gain")
    gain = importance / importance.sum()
    metrics["feature_gain"] = {f: round(float(g), 4) for f, g in zip(FEATURES, gain, strict=True)}
    metrics["provenance"] = {
        "n_ratings": len(df),
        "n_train_ratings": len(sp.train),
        "n_shows": len(ids),
        "n_cold_shows": len(sp.cold),
        "n_unrated_shows": int(cold_mask.sum()) - len(sp.cold),
        "n_ranker_users": len(rows_r),
    }
    metrics["params"] = {"als": asdict(als_p), "two_tower": asdict(tt_p), "ranker": asdict(p)}
    metrics["split"] = asdict(cfg)
    return metrics, booster


@dataclass
class HybridModel:
    """What the API serves: full-data ALS and two-tower models re-ranked by the ranker the eval stage trained."""

    als: AlsModel
    tt: TwoTowerModel
    booster: object
    stats: ItemStats
    params: RankerParams

    def __post_init__(self):
        self.als_cols = np.searchsorted(self.tt.anime_ids, self.als.anime_ids)  # ALS only knows rated shows
        self.cold = ~np.isin(self.tt.anime_ids, self.als.anime_ids)

    @property
    def anime_ids(self) -> np.ndarray:
        return self.tt.anime_ids

    def _als_scores(self, liked: list[int]) -> np.ndarray:
        out = np.full((1, len(self.anime_ids)), np.nan, np.float32)
        pos = np.unique(self.als.positions(liked))
        if len(pos):
            like = weights(np.array([10]), self.als.params.weighting)[0]
            out[0, self.als_cols] = self.als.item_factors @ self.als.fold_in(pos, np.full(len(pos), like))
        return out

    def recommend(self, liked: list[int], k: int, exclude: list[int] = ()) -> tuple[list[tuple[int, float]], int]:
        inputs = sparse.csr_matrix(self.tt.liked_vector(liked))
        known = inputs.nnz
        allowed = np.ones(len(self.anime_ids), bool)
        allowed[self.tt.positions(list(exclude))] = False
        if not known:
            scores = np.where(allowed, self.stats.list_popularity, -np.inf)
        else:
            als, tt = self._als_scores(liked), self.tt.scores(inputs)
            blocked = ~allowed | (inputs.toarray()[0] > 0)
            n, parts = self.params.candidates, (self.booster, als, tt, inputs, self.stats)
            warm = hybrid_scores(*parts, n, allowed & ~self.cold)
            if self.params.cold_slots and self.cold.any():
                cold = hybrid_scores(*parts, n, allowed & self.cold)
                scores = with_cold_slots(warm, cold, self.cold, self.params.cold_slots, blocked[None])[0]
            else:
                scores = np.where(blocked, -np.inf, warm[0])
        top = np.argsort(-scores)[:k]
        top = top[np.isfinite(scores[top])]
        return [(int(self.anime_ids[i]), float(scores[i])) for i in top], known

    def similar(self, anime_id: int, k: int) -> list[tuple[int, float]] | None:
        """Fans also liked (ALS) when the show has ratings, else the closest shows by content (two-tower)."""
        return self.als.similar(anime_id, k) or self.tt.similar(anime_id, k)

    def similar_source(self, anime_id: int) -> str:
        return "als" if len(self.als.positions([anime_id])) else "content"

    @classmethod
    def load(cls, data_dir: Path) -> HybridModel:
        models = data_dir / "models"
        als = AlsModel.load(models / "als")
        tt = TwoTowerModel.load(models / "two_tower")
        return cls(als, tt, *_ranker_parts(models / "ranker", als, tt, data_dir / "features" / "content"))


def _ranker_parts(path: Path, als: AlsModel, tt: TwoTowerModel, content: Path):
    import lightgbm as lgb

    manifest = json.loads((path / "manifest.json").read_text())
    booster = lgb.Booster(model_file=str(path / "ranker.txt"))
    features = ContentFeatures.load(content)
    if not np.array_equal(features.anime_ids, tt.anime_ids) or not np.isin(als.anime_ids, tt.anime_ids).all():
        raise ValueError("ALS, content features and the two-tower model cover different catalogues: run `dvc repro`")
    counts = np.zeros(len(tt.anime_ids))
    counts[np.searchsorted(tt.anime_ids, als.anime_ids)] = als.popularity
    return booster, ItemStats.build(features, counts), RankerParams(**manifest["params"])


def save_ranker(booster, p: RankerParams, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out / "ranker.txt"))
    (out / "manifest.json").write_text(json.dumps({"params": asdict(p), "features": FEATURES}, indent=2) + "\n")


def gated(metrics: dict) -> dict[str, float]:
    flat = {
        f"{view}.{model}.{m}": v
        for view in ("warm", "cold", "mixed")
        for model, ms in metrics[view].items()
        if isinstance(ms, dict)
        for m, v in ms.items()
    }
    ndcg = f"ndcg_at_{K}"
    for name, (num, den) in {
        "lift.warm.hybrid_vs_als": ("warm.hybrid", "warm.als"),
        "lift.cold.hybrid_vs_popularity": ("cold.hybrid", "cold.popularity"),
        "lift.mixed.hybrid_slots_vs_als": ("mixed.hybrid_slots", "mixed.als"),
    }.items():
        d = flat.get(f"{den}.{ndcg}")
        flat[f"{name}.{ndcg}"] = round(flat[f"{num}.{ndcg}"] / d, 3) if d else math.inf
    return flat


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
        tol, old = thresholds["regression_tolerance"], gated(baseline)
        for name in thresholds["minimum"]:
            if name.startswith("lift."):
                continue
            if name in old and name in flat and round(old[name] - flat[name], 9) > tol:
                failures.append(f"{name} regressed: {flat[name]} vs baseline {old[name]} (tolerance {tol})")
    return failures


def content_failures(lock: Path = Path("dvc.lock")) -> list[str]:
    """The content features the ranker used must come from the current scene index and catalogue."""
    md5s = _lock_md5s(lock)
    failures = []
    for dep, producer in {"data/index": "index_scenes", "data/processed/anime.parquet": "ingest_anilist"}.items():
        built = md5s.get((producer, "outs", dep))
        if built and md5s.get(("content_features", "deps", dep)) != built:
            failures.append(
                f"content features were built from a different {dep} than `{producer}` built: "
                "run `dvc repro train_ranker` and commit dvc.lock with the metrics"
            )
    return failures


def lock_failures(metrics_path: Path = METRICS, lock: Path = Path("dvc.lock")) -> list[str]:
    return content_failures(lock) + stage_failures(
        "train_ranker",
        metrics_path,
        upstream={
            "data/processed/interactions.parquet": "build_interactions",
            "data/features/content": "content_features",
            "data/models/als": "train_als",
            "data/models/two_tower": "train_two_tower",
        },
        code=[
            "kagami/recsys/hybrid.py",
            "kagami/recsys/two_tower.py",
            "kagami/recsys/als.py",
            "kagami/recsys/evaluate.py",
        ],
        lock=lock,
    )


def hybrid_params_failures(metrics: dict, params_file: Path = PARAMS, lock: Path = Path("dvc.lock")) -> list[str]:
    sections = {
        "als": ("params", "als"),
        "two_tower": ("params", "two_tower"),
        "ranker": ("params", "ranker"),
        "recs_eval": ("split",),
    }
    return params_failures(
        metrics, params_file, lock, sections, ("ingest_ratings", "build_interactions", "train_als", *HYBRID_STAGES)
    )


def report(metrics: dict, baseline: dict | None, failures: list[str]) -> str:
    base = gated(baseline) if baseline else {}
    lines = ["## Kagami hybrid recommender eval", ""]
    for view in ("warm", "cold", "mixed"):
        models = [m for m, v in metrics[view].items() if isinstance(v, dict)]
        lines += [
            f"**{view}** ({metrics[view]['n_users']:,} test users)",
            "",
            "| Metric | " + " | ".join(models) + " | hybrid baseline |",
            "|---" * (len(models) + 2) + "|",
        ]
        for m in metrics[view][models[0]]:
            row = [str(metrics[view][model][m]) for model in models]
            lines.append(f"| `{m}` | " + " | ".join(row) + f" | {base.get(f'{view}.hybrid.{m}', '–')} |")
        lines.append("")
    flat = gated(metrics)
    lines += [
        f"Hybrid nDCG@{K} is **{flat[f'lift.warm.hybrid_vs_als.ndcg_at_{K}']}×** ALS on warm shows and "
        f"**{flat[f'lift.cold.hybrid_vs_popularity.ndcg_at_{K}']}×** AniList popularity on cold shows; with "
        f"{metrics['params']['ranker']['cold_slots']} cold slots it is "
        f"**{flat[f'lift.mixed.hybrid_slots_vs_als.ndcg_at_{K}']}×** ALS on everything together.",
        f"Ranker feature gain: `{metrics['feature_gain']}`.",
        "",
        "**Gate: " + ("FAILED**" if failures else "passed**"),
    ] + [f"- {f}" for f in failures]
    return "\n".join(lines) + "\n"


def _params() -> tuple[AlsParams, TwoTowerParams, SplitConfig, RankerParams]:
    cfg = yaml.safe_load(PARAMS.read_text())
    return (
        AlsParams(**cfg.get("als", {})),
        TwoTowerParams(**cfg.get("two_tower", {})),
        SplitConfig(**cfg.get("recs_eval", {})),
        RankerParams(**cfg.get("ranker", {})),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--update-baseline", action="store_true")
    sub.add_parser("check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.cmd == "run":
        from kagami.recsys.evaluate import log_run

        als_p, tt_p, cfg, p = _params()
        df = pd.read_parquet(settings.processed_dir / "interactions.parquet")
        metrics, booster = evaluate(df, ContentFeatures.load(settings.content_dir), als_p, tt_p, cfg, p)
        save_ranker(booster, p, settings.data_dir / "models" / "ranker")
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
        if args.update_baseline:
            BASELINE.write_text(json.dumps(metrics, indent=2) + "\n")
        params = {f"{s}.{k}": v for s, d in metrics["params"].items() for k, v in d.items()}
        log_run("hybrid", params, gated(metrics), {"split": "test"})
        log.info("metrics: %s", gated(metrics))
    else:
        metrics = json.loads(METRICS.read_text())
        baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else None
        thresholds = yaml.safe_load(THRESHOLDS.read_text())
        failures = check(metrics, thresholds, baseline, lock_failures() + hybrid_params_failures(metrics))
        text = report(metrics, baseline, failures)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text)
        print(text)
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
