"""Download MyAnimeList user ratings, join them to the AniList catalogue and write data/processed/ratings.parquet.

    python -m kagami.recsys.ratings --users 100000 --min-ratings 10

Source: the User Animelist Dataset (CC BY 4.0, 1.77M users, 148M ratings, scraped 2025):
https://huggingface.co/datasets/mramazan/User-Animelist-Dataset. Its `animeID`s are its own; the MAL id comes
from `mal_url`, and AniList's `idMal` maps that to our `anime_id`. A seeded sample of users keeps ALS fast on CPU.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from kagami.config import settings
from kagami.schemas import RatingSchema

log = logging.getLogger("kagami.recsys.ratings")

DATASET = "mramazan/User-Animelist-Dataset"
REVISION = "6d0f78003440a90ca9a417389f13c47387f0c942"  # pinned so a dataset update can't silently change the data
FILES = ("animes.csv", "ratings.npy")


def download(cache_dir: Path, revision: str = REVISION) -> dict[str, Path]:
    cache_dir = cache_dir / revision[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in FILES:
        path = cache_dir / name
        if not path.exists():
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{name}"
            log.info("downloading %s", url)
            tmp = path.with_suffix(path.suffix + ".part")
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r, tmp.open("wb") as f:
                r.raise_for_status()
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
            tmp.rename(path)
        paths[name] = path
    return paths


def mal_to_anime_id(source_anime: pd.DataFrame, catalogue: pd.DataFrame) -> dict[int, int]:
    """Dataset animeID -> AniList anime_id, via the MAL id in the dataset's mal_url."""
    mal = source_anime["mal_url"].str.extract(r"/anime/(\d+)", expand=False).astype("Int64")
    by_mal = catalogue.dropna(subset=["mal_id"]).set_index("mal_id")["anime_id"]
    by_mal = by_mal[~by_mal.index.duplicated()]
    mapped = mal.map(by_mal)
    keep = mapped.notna()
    return dict(zip(source_anime.loc[keep, "animeID"].astype(int), mapped[keep].astype(int), strict=True))


def build(ratings: np.ndarray, id_map: dict[int, int], n_users: int, min_ratings: int, seed: int = 0) -> pd.DataFrame:
    """Keep ratings of catalogue shows, then a seeded sample of users with at least `min_ratings` of them."""
    src_ids = np.fromiter(id_map, np.int64, len(id_map))
    lookup = np.zeros(int(max(src_ids.max(), ratings[:, 1].max())) + 1, np.int64)
    lookup[src_ids] = np.fromiter(id_map.values(), np.int64, len(id_map))
    anime = lookup[ratings[:, 1]]
    keep = anime > 0
    rows, anime = ratings[keep], anime[keep]
    # a MAL id can occur twice in the source; keep one rating per (user, show) before counting
    _, first = np.unique(rows[:, 0].astype(np.int64) << 32 | anime, return_index=True)
    rows, anime = rows[first], anime[first]
    users, counts = np.unique(rows[:, 0], return_counts=True)
    eligible = users[counts >= min_ratings]
    rng = np.random.default_rng(seed)
    sample = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    keep = np.isin(rows[:, 0], sample)
    df = pd.DataFrame(
        {
            "user_id": rows[keep, 0].astype(np.int64),
            "anime_id": anime[keep],
            "rating": rows[keep, 2].astype(np.int64),
        }
    )
    return df.sort_values(["user_id", "anime_id"], ignore_index=True)


def run(n_users: int, min_ratings: int, seed: int = 0) -> pd.DataFrame:
    paths = download(settings.data_dir / "cache" / "ratings")
    catalogue = pd.read_parquet(settings.processed_dir / "anime.parquet", columns=["anime_id", "mal_id"])
    id_map = mal_to_anime_id(pd.read_csv(paths["animes.csv"], usecols=["animeID", "mal_url"]), catalogue)
    log.info("%d of %d catalogue shows found in the ratings dataset", len(set(id_map.values())), len(catalogue))
    df = RatingSchema.validate(build(np.load(paths["ratings.npy"], mmap_mode="r"), id_map, n_users, min_ratings, seed))
    out = settings.processed_dir / "ratings.parquet"
    df.to_parquet(out, index=False)
    log.info(
        "wrote %d ratings by %d users on %d shows to %s", len(df), df.user_id.nunique(), df.anime_id.nunique(), out
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=100_000)
    parser.add_argument("--min-ratings", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run(args.users, args.min_ratings, args.seed)


if __name__ == "__main__":
    main()
