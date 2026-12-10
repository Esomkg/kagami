"""Offline search evaluation and the CI quality gate.

    python -m kagami.evaluate run      # needs the index + SigLIP; writes metrics/search.json (DVC stage `evaluate`)
    python -m kagami.evaluate check    # no model; fails if metrics are stale, below threshold or regressed

Two tasks, both scored at show level (a show's score is its best scene, i.e. `per_anime=1`):

* text -> show: each query in evals/search_queries.yaml has a relevant set derived from AniList tags/genres.
  precision@10, nDCG@10 and lift@10 (precision divided by the share of relevant shows in the catalogue).
* image -> show: leave-one-out. A trailer frame is the query, it is removed from the candidates, and the
  show's other images (other trailer frames, cover, banner) must be found. hit@1, hit@10, MRR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kagami.config import settings
from kagami.embeddings import Embedder

log = logging.getLogger("kagami.evaluate")

QUERIES = Path("evals/search_queries.yaml")
THRESHOLDS = Path("evals/thresholds.yaml")
BASELINE = Path("evals/baseline.json")
METRICS = Path("metrics/search.json")
REPORT = Path("evals/reports/search.md")
TEMPLATES = {"plain": "{q}", "anime_screenshot": "an anime screenshot of {q}"}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _lock_md5s(lock: Path) -> dict[tuple[str, str, str], str]:
    stages = yaml.safe_load(lock.read_text()).get("stages", {}) if lock.exists() else {}
    return {
        (stage, kind, entry["path"]): entry["md5"]
        for stage, body in stages.items()
        for kind in ("deps", "outs")
        for entry in body.get(kind, [])
    }


def stage_failures(
    stage: str, metrics_path: Path, upstream: dict[str, str], code: list[str], lock: Path = Path("dvc.lock")
) -> list[str]:
    """Use dvc.lock as proof of provenance: the metrics file must be the output DVC recorded for `stage`, computed
    from the data the upstream stages recorded (`upstream`: dep path -> producing stage) and from the current
    `code` files."""
    md5s = _lock_md5s(lock)
    rerun = f"run `dvc repro {stage}` and commit dvc.lock with the metrics"
    if (stage, "outs", str(metrics_path)) not in md5s:
        return [f"dvc.lock has no `{stage}` stage output for {metrics_path}: {rerun}"]
    failures = []
    if md5s[(stage, "outs", str(metrics_path))] != _md5(metrics_path):
        failures.append(f"{metrics_path} is not the file `dvc repro {stage}` produced: {rerun}")
    for dep, producer in upstream.items():
        produced = md5s.get((producer, "outs", dep))
        if produced and md5s.get((stage, "deps", dep)) != produced:
            failures.append(f"metrics were computed on a different {dep} than `{producer}` built: {rerun}")
    for dep in code:
        recorded = md5s.get((stage, "deps", dep))
        if recorded and Path(dep).exists() and recorded != _md5(Path(dep)):
            failures.append(f"{dep} changed since the metrics were computed: {rerun}")
    return failures


def lock_failures(metrics_path: Path = METRICS, lock: Path = Path("dvc.lock")) -> list[str]:
    """Search metrics must come from the index `index_scenes` built and the current queries and eval code."""
    return stage_failures(
        "evaluate", metrics_path, {"data/index": "index_scenes"}, [str(QUERIES), "kagami/evaluate.py"], lock
    )


@dataclass
class EvalIndex:
    scenes: pd.DataFrame
    embeddings: np.ndarray
    anime: pd.DataFrame

    def __post_init__(self):
        self.anime_ids = self.anime["anime_id"].to_numpy()
        pos = {a: i for i, a in enumerate(self.anime_ids)}
        self.scene_show = self.scenes["anime_id"].map(pos).to_numpy()

    def show_scores(self, query: np.ndarray, exclude: int | None = None) -> np.ndarray:
        """Best scene score per show (shows without scenes get -inf)."""
        scores = self.embeddings @ query.astype(np.float32)
        if exclude is not None:
            scores[exclude] = -np.inf
        best = np.full(len(self.anime_ids), -np.inf, np.float32)
        np.maximum.at(best, self.scene_show, scores)
        return best


def relevant_shows(anime: pd.DataFrame, tags: list[str], genres: list[str]) -> np.ndarray:
    tags, genres = set(tags), set(genres)
    return np.fromiter(
        (bool(tags & set(t)) or bool(genres & set(g)) for t, g in zip(anime["tags"], anime["genres"], strict=True)),
        bool,
        len(anime),
    )


def ndcg_at_k(rel_sorted: np.ndarray, n_relevant: int, k: int) -> float:
    gains = rel_sorted[:k] / np.log2(np.arange(2, min(k, len(rel_sorted)) + 2))
    ideal = (1 / np.log2(np.arange(2, min(k, n_relevant) + 2))).sum()
    return float(gains.sum() / ideal) if ideal else 0.0


def eval_text(idx: EvalIndex, embedder: Embedder, queries: list[dict], template: str, k: int = 10) -> dict:
    return eval_vectors(idx, queries, embedder.embed_texts([template.format(q=q["q"]) for q in queries]), k)


def eval_vectors(idx: EvalIndex, queries: list[dict], vecs: np.ndarray, k: int = 10) -> dict:
    """Text -> show metrics for already-embedded queries (one vector per query)."""
    per_query = {}
    for q, vec in zip(queries, vecs, strict=True):
        rel = relevant_shows(idx.anime, q.get("tags", []), q.get("genres", []))
        order = np.argsort(-idx.show_scores(vec))
        rel_sorted = rel[order].astype(float)
        p = float(rel_sorted[:k].mean())
        base = float(rel.mean())
        per_query[q["id"]] = {
            "precision_at_10": round(p, 4),
            "ndcg_at_10": round(ndcg_at_k(rel_sorted, int(rel.sum()), k), 4),
            "lift_at_10": round(p / base, 2) if base else 0.0,
            "n_relevant": int(rel.sum()),
            "top": idx.anime["title"].to_numpy()[order[:3]].tolist(),
        }
    agg = {m: round(float(np.mean([v[m] for v in per_query.values()])), 4) for m in ("precision_at_10", "ndcg_at_10")}
    agg["lift_at_10"] = round(float(np.median([v["lift_at_10"] for v in per_query.values()])), 2)
    return {"summary": agg, "per_query": per_query}


def eval_image(idx: EvalIndex, n: int = 300, seed: int = 0) -> dict:
    trailer = idx.scenes.index[(idx.scenes["kind"] == "trailer")].to_numpy()
    counts = idx.scenes["anime_id"].value_counts()
    trailer = trailer[idx.scenes.loc[trailer, "anime_id"].map(counts).to_numpy() >= 2]
    # one query frame per show, so popular franchises with many images don't dominate
    per_show = idx.scenes.loc[trailer].groupby("anime_id").head(1).index.to_numpy()
    rng = np.random.default_rng(seed)
    sample = rng.choice(per_show, size=min(n, len(per_show)), replace=False)
    ranks = []
    for i in sample:
        best = idx.show_scores(idx.embeddings[i], exclude=int(i))
        target = idx.scene_show[i]
        ranks.append(int((best > best[target]).sum()) + 1)
    r = np.asarray(ranks)
    return {
        "summary": {
            "hit_at_1": round(float((r <= 1).mean()), 4),
            "hit_at_10": round(float((r <= 10).mean()), 4),
            "mrr": round(float((1 / r).mean()), 4),
        },
        "n_queries": len(r),
    }


def run(index_dir: Path, embedder: Embedder, queries_path: Path = QUERIES, image_n: int = 300) -> dict:
    from kagami.store import SceneIndex

    si = SceneIndex.load(index_dir)
    idx = EvalIndex(si.scenes.reset_index(drop=True), si.embeddings, si.anime.reset_index(drop=True))
    queries = yaml.safe_load(queries_path.read_text())["queries"]
    templates = dict(TEMPLATES)
    chosen = next((n for n, t in templates.items() if t == settings.text_query_template), "configured")
    templates.setdefault(chosen, settings.text_query_template)
    text = {name: eval_text(idx, embedder, queries, t) for name, t in templates.items()}
    return {
        "text": text[chosen],
        "text_templates": {name: r["summary"] for name, r in text.items()},
        "text_template": chosen,
        "text_template_string": settings.text_query_template,
        "image": eval_image(idx, n=image_n),
        "provenance": {
            "model": si.manifest.get("model"),
            "n_scenes": len(si.scenes),
        },
    }


def gated(metrics: dict) -> dict[str, float]:
    """The flat metric names the thresholds and baseline refer to."""
    return {
        **{f"text.{k}": v for k, v in metrics["text"]["summary"].items()},
        **{f"image.{k}": v for k, v in metrics["image"]["summary"].items()},
    }


def check(metrics: dict, thresholds: dict, baseline: dict | None, provenance_failures: list[str]) -> list[str]:
    failures = list(provenance_failures)
    if metrics.get("text_template_string") != settings.text_query_template:
        failures.append(
            f"metrics score the text template {metrics.get('text_template_string')!r} but the API uses "
            f"{settings.text_query_template!r}: rerun the eval"
        )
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
            old, value = old_flat.get(name), flat.get(name)
            # rounding guard so a drop of exactly `tol` is allowed despite float error
            if old is not None and value is not None and round(old - value, 9) > tol:
                failures.append(f"{name} regressed: {value} vs baseline {old} (tolerance {tol})")
    return failures


def report(metrics: dict, baseline: dict | None, failures: list[str]) -> str:
    flat, base = gated(metrics), gated(baseline) if baseline else {}
    lines = ["## Kagami search eval", "", "| Metric | Value | Baseline |", "|---|---|---|"]
    lines += [f"| `{k}` | {v} | {base.get(k, '–')} |" for k, v in flat.items()]
    lines += [
        "",
        f"Model `{metrics['provenance']['model']}`, {metrics['provenance']['n_scenes']} scenes, "
        f"{metrics['image']['n_queries']} image queries, text template `{metrics['text_template']}`.",
        "",
    ]
    lines += ["| Text template | precision@10 | nDCG@10 |", "|---|---|---|"]
    lines += [f"| `{n}` | {s['precision_at_10']} | {s['ndcg_at_10']} |" for n, s in metrics["text_templates"].items()]
    worst = sorted(metrics["text"]["per_query"].items(), key=lambda kv: kv[1]["ndcg_at_10"])[:5]
    lines += ["", "Weakest text queries:", "", "| Query | P@10 | nDCG@10 | Top 3 |", "|---|---|---|---|"]
    lines += [f"| {q} | {v['precision_at_10']} | {v['ndcg_at_10']} | {'; '.join(v['top'])} |" for q, v in worst]
    lines += ["", "**Gate: " + ("FAILED**" if failures else "passed**")] + [f"- {f}" for f in failures]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--image-queries", type=int, default=300)
    r.add_argument("--update-baseline", action="store_true")
    sub.add_parser("check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    thresholds = yaml.safe_load(THRESHOLDS.read_text())

    if args.cmd == "run":
        from kagami.embeddings import get_embedder
        from kagami.store import SceneIndex

        model = SceneIndex.load(settings.index_dir).manifest["model"]
        metrics = run(settings.index_dir, get_embedder(model, settings.embed_batch_size), image_n=args.image_queries)
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
        if args.update_baseline:
            BASELINE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
        log.info("metrics: %s", gated(metrics))
    else:
        metrics = json.loads(METRICS.read_text())
        baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else None
        failures = check(metrics, thresholds, baseline, lock_failures())
        text = report(metrics, baseline, failures)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text)
        print(text)
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
