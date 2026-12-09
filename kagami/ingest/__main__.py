"""Fetch anime metadata from AniList, validate it and write data/processed/anime.parquet.

python -m kagami.ingest --limit 2000
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from kagami.config import settings
from kagami.ingest.anilist import AniListClient
from kagami.ingest.transform import to_frame
from kagami.schemas import AnimeSchema

log = logging.getLogger("kagami.ingest")


def run(limit: int, min_tag_rank: int = settings.min_tag_rank, client: AniListClient | None = None) -> pd.DataFrame:
    client = client or AniListClient()
    records = list(client.iter_popular_anime(limit))
    # Validate before writing anything, so a rejected refresh leaves the previous raw + processed pair intact.
    df = AnimeSchema.validate(to_frame(records, min_tag_rank), lazy=True)
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    raw_path = settings.raw_dir / "anilist_anime.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = settings.processed_dir / "anime.parquet"
    df.to_parquet(out, index=False)
    log.info("wrote %d anime to %s", len(df), out)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--min-tag-rank", type=int, default=settings.min_tag_rank)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run(args.limit, args.min_tag_rank)


if __name__ == "__main__":
    main()
