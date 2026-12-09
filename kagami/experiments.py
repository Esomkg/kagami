"""The "For you" A/B test: ALS (control) against the hybrid recommender (treatment), measured on real clicks.

Assignment hashes the experiment name with the visitor id, so a visitor keeps their arm across visits and servers
without any stored state. /recommend logs each exposure server-side (type "recommend", with its request_id), and the
frontend logs clicks with that request_id, so every click is attributed to the arm that produced the row.

    python -m kagami.experiments report            # reads data/processed/events.parquet

The report compares, per arm, the share of exposed visitors who clicked a recommendation (conversion) and each
visitor's clicks per recommended show displayed (CTR), with 95% confidence intervals, and checks for sample-ratio
mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from kagami.config import settings

CONTROL, TREATMENT = "als", "hybrid"
MIN_VISITORS = 100  # per arm, before the report calls a winner
REPORT = Path("evals/reports/ab.md")
METRICS = Path("evals/reports/ab.json")


def assign(visitor_id: str, experiment: str, treatment_share: float) -> str:
    digest = hashlib.sha256(f"{experiment}:{visitor_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return TREATMENT if bucket < treatment_share else CONTROL


def per_visitor(events: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """One row per exposed visitor: arm, exposures, impressions (shows displayed), clicks on the rows they saw."""
    exp = events[(events["type"] == "recommend") & (events["experiment"] == experiment)]
    exp = exp.drop_duplicates("request_id")  # Firehose delivers at least once
    arms = exp.groupby("visitor_id")["variant"].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "mixed")
    exposures = exp.groupby("visitor_id").size()
    impressions = exp["anime_ids"].map(lambda ids: max(len(ids), 1)).groupby(exp["visitor_id"]).sum()
    shown = exp.set_index("request_id")["visitor_id"]
    clicks = events[
        (events["type"] == "click") & (events["surface"] == "for_you") & events["request_id"].isin(shown.index)
    ].drop_duplicates(["ts", "visitor_id", "request_id", "position"])
    # a click counts for the visitor whose exposure it answers, not whoever sent it
    clicks = clicks[clicks["visitor_id"].to_numpy() == shown.loc[clicks["request_id"]].to_numpy()]
    n_clicks = clicks.groupby("visitor_id").size()
    df = (
        pd.DataFrame({"variant": arms, "exposures": exposures, "impressions": impressions})
        .join(n_clicks.rename("clicks"))
        .fillna({"clicks": 0})
    )
    df["clicks"] = df["clicks"].astype(int)
    return df[df["variant"] != "mixed"]


def _proportion_ci(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float, float]:
    """Difference p2 - p1, its 95% Wald interval, and the two-proportion z-test p-value."""
    p1, p2 = x1 / n1, x2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pooled = (x1 + x2) / (n1 + n2)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    p = 2 * stats.norm.sf(abs(p2 - p1) / se0) if se0 else 1.0
    return p2 - p1, se, p


def analyse(visitors: pd.DataFrame, treatment_share: float) -> dict:
    arms = {}
    for arm in (CONTROL, TREATMENT):
        v = visitors[visitors["variant"] == arm]
        n = len(v)
        ctr = (v["clicks"] / v["impressions"]).to_numpy(float)
        arms[arm] = {
            "visitors": n,
            "exposures": int(v["exposures"].sum()),
            "impressions": int(v["impressions"].sum()),
            "clicks": int(v["clicks"].sum()),
            "conversion": round(float((v["clicks"] > 0).mean()), 4) if n else None,
            "ctr": round(float(ctr.mean()), 4) if n else None,
            "_ctr": ctr,
            "_converted": int((v["clicks"] > 0).sum()),
        }
    c, t = arms[CONTROL], arms[TREATMENT]
    out: dict = {"treatment_share": treatment_share}
    total = c["visitors"] + t["visitors"]
    if total:
        expected = [total * (1 - treatment_share), total * treatment_share]
        out["srm_p_value"] = round(float(stats.chisquare([c["visitors"], t["visitors"]], expected).pvalue), 4)
    if c["visitors"] >= 2 and t["visitors"] >= 2:
        diff, se, p = _proportion_ci(c["_converted"], c["visitors"], t["_converted"], t["visitors"])
        out["conversion_diff"] = {
            "value": round(diff, 4),
            "ci95": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
            "p_value": round(p, 4),
        }
        welch = stats.ttest_ind(t["_ctr"], c["_ctr"], equal_var=False)
        d = float(t["_ctr"].mean() - c["_ctr"].mean())
        se = math.sqrt(t["_ctr"].var(ddof=1) / len(t["_ctr"]) + c["_ctr"].var(ddof=1) / len(c["_ctr"]))
        out["ctr_diff"] = {
            "value": round(d, 4),
            "ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)],
            "p_value": round(float(welch.pvalue), 4) if np.isfinite(welch.pvalue) else 1.0,
        }
    for arm in arms.values():
        del arm["_ctr"], arm["_converted"]
    out["arms"] = arms
    out["verdict"] = verdict(out)
    return out


def verdict(result: dict) -> str:
    arms = result["arms"]
    if min(arms[CONTROL]["visitors"], arms[TREATMENT]["visitors"]) < MIN_VISITORS:
        return f"not enough data (need {MIN_VISITORS} visitors per arm)"
    if result.get("srm_p_value", 1) < 0.001:
        return "sample ratio mismatch: assignment or logging is broken, don't trust the result"
    ctr = result["ctr_diff"]
    if ctr["p_value"] < 0.05:
        return f"{TREATMENT if ctr['value'] > 0 else CONTROL} wins on CTR"
    return "no significant difference in CTR"


def report(result: dict, experiment: str) -> str:
    a = result["arms"]
    lines = [
        f"## A/B test `{experiment}`: {CONTROL} (control) vs {TREATMENT} (treatment)",
        "",
        "| Arm | Visitors | Exposures | Clicks | Conversion | CTR |",
        "|---|---|---|---|---|---|",
    ]
    for arm in (CONTROL, TREATMENT):
        r = a[arm]
        lines.append(f"| {arm} | {r['visitors']} | {r['exposures']} | {r['clicks']} | {r['conversion']} | {r['ctr']} |")
    lines.append("")
    for key, label in (("ctr_diff", "CTR"), ("conversion_diff", "Conversion")):
        if key in result:
            d = result[key]
            lines.append(
                f"- {label} difference ({TREATMENT} − {CONTROL}): **{d['value']:+}**, "
                f"95% CI {d['ci95']}, p = {d['p_value']}"
            )
    if "srm_p_value" in result:
        lines.append(
            f"- Sample-ratio check: p = {result['srm_p_value']} (expected treatment share {result['treatment_share']})"
        )
    lines += ["", f"**Verdict: {result['verdict']}**"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--events", type=Path, default=settings.processed_dir / "events.parquet")
    r.add_argument("--experiment", default=settings.recs_experiment)
    r.add_argument("--simulated", choices=["include", "exclude", "only"], default="include")
    args = parser.parse_args()
    events = pd.read_parquet(args.events)
    sim = events["visitor_id"].str.startswith("sim-")
    events = events[~sim] if args.simulated == "exclude" else events[sim] if args.simulated == "only" else events
    result = analyse(per_visitor(events, args.experiment), settings.recs_treatment_share)
    text = report(result, args.experiment)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    METRICS.write_text(json.dumps(result, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
