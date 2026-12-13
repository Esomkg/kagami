"""Offline eval and CI gate for the M8 LLM layer.

    python -m kagami.llm_eval run     # needs the index, SigLIP, the hybrid model and Bedrock; writes metrics/llm.json
    python -m kagami.llm_eval check   # no model, no AWS; fails if metrics are stale or the gate is not met

* Query rewrite: text -> show precision@10 / nDCG@10 (M2's relevance sets) for plain vs rewritten search, on
  conversational queries (evals/rewrite_queries.yaml; rewriting must beat plain) and on M2's visual queries
  (evals/search_queries.yaml; rewriting must not hurt them).
* Explanations: for popular seed shows, explain the hybrid model's top recommendation. The share that passes the
  grounding check (names a liked show, no other show, <= 30 words) must clear a floor; tokens and latency are
  reported so the daily budget can be sized.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from kagami import explain as explain_mod
from kagami import rewrite as rewrite_mod
from kagami.config import settings
from kagami.evaluate import QUERIES, EvalIndex, eval_vectors, stage_failures
from kagami.llm import LLMGuard, build_llm

log = logging.getLogger("kagami.llm_eval")

VAGUE = Path("evals/rewrite_queries.yaml")
THRESHOLDS = Path("evals/llm_thresholds.yaml")
METRICS = Path("metrics/llm.json")
REPORT = Path("evals/reports/llm.md")
CODE = ["kagami/llm_eval.py", "kagami/llm.py", "kagami/rewrite.py", "kagami/explain.py"]


def rewrite_eval(idx: EvalIndex, embedder, guard: LLMGuard, queries: list[dict]) -> dict:
    plain = eval_vectors(idx, queries, embedder.embed_texts([q["q"] for q in queries]))
    rewrites = {q["id"]: rewrite_mod.rewrite(guard, q["q"]) for q in queries}
    vecs = np.stack([rewrite_mod.fused_vector(embedder, q["q"], rewrites[q["id"]]) for q in queries])
    fused = eval_vectors(idx, queries, vecs)
    per_query = {
        q["id"]: {
            "q": q["q"],
            "rewrites": rewrites[q["id"]],
            "plain_p10": plain["per_query"][q["id"]]["precision_at_10"],
            "rewrite_p10": fused["per_query"][q["id"]]["precision_at_10"],
        }
        for q in queries
    }
    return {
        "plain": plain["summary"],
        "rewrite": fused["summary"],
        "rewritten_share": round(float(np.mean([bool(r) for r in rewrites.values()])), 4),
        "per_query": per_query,
    }


def explain_eval(guard: LLMGuard, catalogue: list[dict], n: int) -> dict:
    from kagami.recsys.hybrid import HybridModel

    model = HybridModel.load(settings.data_dir)
    ex = explain_mod.Explainer(guard, catalogue)
    seeds = sorted(catalogue, key=lambda a: -(a.get("popularity") or 0))[:n]
    results, before = [], guard.stats()
    for seed in seeds:
        ranked, known = model.recommend([int(seed["anime_id"])], 5, [])
        target = next((aid for aid, _ in ranked if aid in ex.shows), None) if known else None
        if target is None:
            continue
        start = time.perf_counter()
        out = ex.explain(int(target), [int(seed["anime_id"])])
        results.append(
            {
                "liked": seed["title"],
                "recommended": ex.shows[int(target)]["title"],
                "reason": out.reason,
                "source": out.source,
                "rejected": out.rejected,
                "raw": guard.cached(f"explain:{explain_mod.PROMPT_VERSION}:{target}:{seed['anime_id']}"),
                "words": len(out.reason.split()),
                "ms": round((time.perf_counter() - start) * 1000, 1),
            }
        )
    after = guard.stats()
    calls = max(1, after["calls"] - before["calls"])
    ms = sorted(r["ms"] for r in results if r["source"] == "llm") or [0.0]
    return {
        "summary": {
            "n": len(results),
            "grounded_rate": round(float(np.mean([r["source"] == "llm" for r in results])), 4),
            "rejected": {k: sum(r["rejected"] == k for r in results) for k in ("no_reply", "unparsable", "ungrounded")},
            "avg_words": round(float(np.mean([r["words"] for r in results])), 2),
            "tokens_per_call": round((after["tokens"] - before["tokens"]) / calls, 1),
            "p95_ms": ms[int(0.95 * (len(ms) - 1))],
        },
        "examples": results,
    }


def run(n_explain: int = 40) -> dict:
    from kagami.api import default_embedder
    from kagami.store import SceneIndex

    llm = build_llm("bedrock" if settings.llm_provider == "off" else settings.llm_provider, patient=True)
    guard = LLMGuard(llm, daily_token_budget=0, requests_per_ip_hour=0)
    si = SceneIndex.load(settings.index_dir)
    idx = EvalIndex(si.scenes.reset_index(drop=True), si.embeddings, si.anime.reset_index(drop=True))
    embedder = default_embedder()
    vague = yaml.safe_load(VAGUE.read_text())["queries"]
    visual = yaml.safe_load(QUERIES.read_text())["queries"]
    metrics = {
        "model": llm.model_id,
        "prompts": {"rewrite": rewrite_mod.PROMPT_VERSION, "explain": explain_mod.PROMPT_VERSION},
        "rewrite_vague": rewrite_eval(idx, embedder, guard, vague),
        "rewrite_visual": rewrite_eval(idx, embedder, guard, visual),
        "explain": explain_eval(guard, si.anime.to_dict("records"), n_explain),
    }
    stats = guard.stats()
    metrics["usage"] = {k: stats[k] for k in ("calls", "failures", "tokens", "cost_usd")}
    return metrics


def check(metrics: dict, thresholds: dict, provenance: list[str]) -> list[str]:
    failures = list(provenance)
    vague, visual, ex = metrics["rewrite_vague"], metrics["rewrite_visual"], metrics["explain"]["summary"]
    for m in ("precision_at_10", "ndcg_at_10"):
        gain = vague["rewrite"][m] - vague["plain"][m]
        if gain < thresholds["vague_min_gain"][m]:
            failures.append(
                f"rewrite must beat plain search on conversational queries by {thresholds['vague_min_gain'][m]} {m}: "
                f"{vague['rewrite'][m]} vs {vague['plain'][m]}"
            )
        drop = visual["plain"][m] - visual["rewrite"][m]
        if drop > thresholds["visual_max_drop"]:
            failures.append(f"rewrite hurts visual queries: {m} {visual['rewrite'][m]} vs plain {visual['plain'][m]}")
    if not ex.get("n"):
        failures.append("no explanations were evaluated")
    elif ex["grounded_rate"] < thresholds["explain_min_grounded_rate"]:
        failures.append(f"only {ex['grounded_rate']:.0%} of explanations were grounded")
    if ex["avg_words"] > thresholds["explain_max_avg_words"]:
        failures.append(f"explanations average {ex['avg_words']} words")
    if ex["tokens_per_call"] > thresholds["explain_max_tokens_per_call"]:
        failures.append(f"explanations use {ex['tokens_per_call']} tokens per call")
    return failures


def report(metrics: dict, failures: list[str]) -> str:
    v, s, ex = metrics["rewrite_vague"], metrics["rewrite_visual"], metrics["explain"]
    lines = [
        f"## LLM layer gate: {'FAIL' if failures else 'PASS'} ({metrics['model']})",
        "",
        "| Queries | Metric | Plain | Rewritten |",
        "|---|---|---|---|",
    ]
    for name, r in (("conversational", v), ("visual (M2)", s)):
        for m in ("precision_at_10", "ndcg_at_10"):
            lines.append(f"| {name} | {m} | {r['plain'][m]} | {r['rewrite'][m]} |")
    e = ex["summary"]
    lines += [
        "",
        f"Explanations: {e['grounded_rate']:.0%} grounded of {e['n']}, {e['avg_words']} words on average, "
        f"{e['tokens_per_call']} tokens per call, p95 {e['p95_ms']} ms.",
        f"Eval cost: {metrics['usage']['tokens']} tokens, ${metrics['usage']['cost_usd']}.",
        "",
        "| Liked | Recommended | Why this? |",
        "|---|---|---|",
        *[f"| {x['liked']} | {x['recommended']} | {x['reason']} ({x['source']}) |" for x in ex["examples"][:8]],
    ]
    if failures:
        lines += ["", "### Failures", *[f"- {f}" for f in failures]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--explanations", type=int, default=40)
    sub.add_parser("check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.cmd == "run":
        metrics = run(args.explanations)
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    metrics = json.loads(METRICS.read_text())
    # only the index: retraining the recommender changes which shows get explained, not whether the gate holds
    upstream = {"data/index": "index_scenes"}
    provenance = stage_failures("evaluate_llm", METRICS, upstream, CODE + [str(VAGUE), str(QUERIES)])
    failures = check(metrics, yaml.safe_load(THRESHOLDS.read_text()), provenance if args.cmd == "check" else [])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report(metrics, failures))
    print(REPORT.read_text())
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
