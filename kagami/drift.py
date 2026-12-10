"""Drift checks with Evidently: is what visitors do now still what the models were trained on?

    python -m kagami.drift --days 7

Two comparisons, each skipped while either side has fewer than --min-rows rows:
- items: the shows visitors liked or clicked in the last `days`, against the shows MyAnimeList users liked in the
  training data, described by format, primary genre, season year and catalogue popularity percentile;
- queries: searches in the last `days` against the `days` before, by search mode, query length and result count.

Writes an HTML report per comparison, evals/reports/drift.md and drift.json; `--github-output` also sets
`drift=true|false`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from kagami.config import settings

log = logging.getLogger("kagami.drift")

REPORTS = Path("evals/reports")
LIKE_THRESHOLD = 8
ITEM_COLUMNS = {"categorical": ["format", "genre"], "numerical": ["season_year", "popularity_pct"]}
QUERY_COLUMNS = {"categorical": ["mode"], "numerical": ["query_words", "results"]}


def item_features(anime_ids: pd.Series, catalogue: pd.DataFrame) -> pd.DataFrame:
    cat = catalogue.set_index("anime_id")
    feats = pd.DataFrame(
        {
            "format": cat["format"].fillna("unknown").astype(str),
            "genre": cat["genres"].map(lambda g: g[0] if g is not None and len(g) else "none"),
            "season_year": cat["season_year"].astype("float"),
            "popularity_pct": cat["popularity"].rank(pct=True),
        }
    )
    ids = anime_ids[anime_ids.isin(feats.index)]
    return feats.loc[ids.to_numpy()].reset_index(drop=True)


def query_features(searches: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "mode": searches["mode"].fillna("text").astype(str),
            "query_words": searches["query"].fillna("").str.split().str.len().astype(float),
            "results": searches["results"].astype("float"),
        }
    ).reset_index(drop=True)


def compare(reference: pd.DataFrame, current: pd.DataFrame, columns: dict, html: Path) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(categorical_columns=columns["categorical"], numerical_columns=columns["numerical"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snapshot = Report([DataDriftPreset()]).run(
            Dataset.from_pandas(current, data_definition=definition),
            Dataset.from_pandas(reference, data_definition=definition),
        )
    html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html))
    out = {"reference_rows": len(reference), "current_rows": len(current), "columns": {}}
    for metric in snapshot.dict()["metrics"]:
        cfg, value = metric["config"], metric["value"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            out["drifted_share"] = round(float(value["share"]), 4)
        elif cfg["type"].endswith("ValueDrift"):
            p, threshold = float(value), cfg["threshold"]
            # Evidently reports a p-value for statistical tests (drift when below) and a distance otherwise
            drifted = p < threshold if "p_value" in cfg["method"] else p > threshold
            out["columns"][cfg["column"]] = {"method": cfg["method"], "score": round(p, 6), "drifted": drifted}
    out["drift"] = out.get("drifted_share", 0) >= 0.5
    return out


def run(
    events: pd.DataFrame,
    ratings: pd.DataFrame,
    catalogue: pd.DataFrame,
    days: int,
    min_rows: int,
    now: datetime | None = None,
    reports: Path = REPORTS,
) -> dict:
    now = now or datetime.now(timezone.utc)
    recent = events[events["ts"] > now - timedelta(days=days)]
    previous = events[(events["ts"] <= now - timedelta(days=days)) & (events["ts"] > now - timedelta(days=2 * days))]
    result: dict = {"days": days, "now": now.isoformat()}

    liked = ratings[ratings["rating"] >= LIKE_THRESHOLD]["anime_id"]
    reference = item_features(liked.sample(min(len(liked), 50_000), random_state=0), catalogue)
    shows = recent[recent["type"].isin(["like", "click"]) & recent["anime_id"].notna()]["anime_id"].astype("int64")
    current = item_features(shows, catalogue)
    if len(current) >= min_rows:
        result["items"] = compare(reference, current, ITEM_COLUMNS, reports / "drift_items.html")
    else:
        result["items"] = {"skipped": f"{len(current)} recent likes/clicks, need {min_rows}"}

    ref_q = query_features(previous[previous["type"] == "search"])
    cur_q = query_features(recent[recent["type"] == "search"])
    if min(len(ref_q), len(cur_q)) >= min_rows:
        result["queries"] = compare(ref_q, cur_q, QUERY_COLUMNS, reports / "drift_queries.html")
    else:
        result["queries"] = {"skipped": f"{len(ref_q)} earlier and {len(cur_q)} recent searches, need {min_rows} each"}
    result["drift"] = any(result[k].get("drift", False) for k in ("items", "queries"))
    return result


def summary(result: dict) -> str:
    lines = [f"## Drift check (last {result['days']} days)", ""]
    for name in ("items", "queries"):
        r = result[name]
        if "skipped" in r:
            lines.append(f"- **{name}:** skipped ({r['skipped']})")
            continue
        drifted = [c for c, v in r["columns"].items() if v["drifted"]]
        lines.append(
            f"- **{name}:** {r['current_rows']} rows vs {r['reference_rows']} reference; "
            f"drifted columns: {', '.join(drifted) or 'none'} → **{'DRIFT' if r['drift'] else 'ok'}**"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--min-rows", type=int, default=30)
    parser.add_argument("--events", type=Path, default=settings.processed_dir / "events.parquet")
    parser.add_argument("--github-output", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    result = run(
        pd.read_parquet(args.events),
        pd.read_parquet(settings.processed_dir / "ratings.parquet", columns=["anime_id", "rating"]),
        pd.read_parquet(settings.processed_dir / "anime.parquet"),
        args.days,
        args.min_rows,
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "drift.json").write_text(json.dumps(result, indent=2) + "\n")
    text = summary(result)
    (REPORTS / "drift.md").write_text(text)
    print(text)
    if args.github_output and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"drift={'true' if result['drift'] else 'false'}\n")


if __name__ == "__main__":
    main()
