"""Training interactions: MyAnimeList ratings plus what Kagami's own visitors liked and clicked.

    python -m kagami.recsys.interactions --like-rating 10 --click-rating 7

Each visitor becomes an extra user. A like counts as `like_rating` (unliked shows are dropped) and a click on a show
as `click_rating`, kept below the eval's like threshold so clicks train the models without becoming test targets.
Simulated visitors (ids starting "sim-") replay MyAnimeList users and are left out, or they would leak test users'
held-out shows into training.
"""

from __future__ import annotations

import argparse
import hashlib
import logging

import numpy as np
import pandas as pd

from kagami.config import settings
from kagami.schemas import RatingSchema

log = logging.getLogger("kagami.recsys.interactions")

VISITOR_ID_BASE = 1 << 40  # above every MyAnimeList user id


def visitor_user_id(visitor_id: str) -> int:
    return VISITOR_ID_BASE + int.from_bytes(hashlib.sha256(visitor_id.encode()).digest()[:5], "big")


def visitor_ratings(
    events: pd.DataFrame,
    catalogue: np.ndarray,
    like_rating: int,
    click_rating: int,
    min_interactions: int,
    include_simulated: bool = False,
) -> pd.DataFrame:
    ev = events[events["type"].isin(["like", "unlike", "click"]) & events["anime_id"].notna()]
    if not include_simulated:
        ev = ev[~ev["visitor_id"].str.startswith("sim-")]
    ev = ev[ev["anime_id"].astype("int64").isin(catalogue)].sort_values("ts", kind="stable")
    liked: dict[tuple[str, int], bool] = {}
    clicked: set[tuple[str, int]] = set()
    for visitor, kind, anime in zip(ev["visitor_id"], ev["type"], ev["anime_id"].astype("int64"), strict=True):
        key = (visitor, int(anime))
        if kind == "click":
            clicked.add(key)
        else:
            liked[key] = kind == "like"
    # an unlike is the only negative signal we get: it drops the show, clicks included
    ratings = {key: click_rating for key in clicked if liked.get(key, True)}
    ratings.update({key: like_rating for key, on in liked.items() if on})
    df = pd.DataFrame(
        [(v, a, r) for (v, a), r in ratings.items()], columns=["visitor_id", "anime_id", "rating"]
    ).astype({"anime_id": "int64", "rating": "int64"})
    counts = df.groupby("visitor_id")["anime_id"].transform("size")
    df = df[counts >= min_interactions]
    df.insert(0, "user_id", df.pop("visitor_id").map(visitor_user_id).astype("int64"))
    return df


def build(ratings: pd.DataFrame, events: pd.DataFrame, catalogue: np.ndarray, **kwargs) -> pd.DataFrame:
    visitors = visitor_ratings(events, catalogue, **kwargs)
    df = pd.concat([ratings, visitors], ignore_index=True)
    return RatingSchema.validate(df.sort_values(["user_id", "anime_id"], ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--like-rating", type=int, default=10)
    parser.add_argument("--click-rating", type=int, default=7)
    parser.add_argument("--min-interactions", type=int, default=2)
    parser.add_argument("--include-simulated", type=lambda s: s.lower() == "true", default=False)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ratings = pd.read_parquet(settings.processed_dir / "ratings.parquet")
    events = pd.read_parquet(settings.processed_dir / "events.parquet")
    catalogue = pd.read_parquet(settings.processed_dir / "anime.parquet", columns=["anime_id"])["anime_id"].to_numpy()
    df = build(
        ratings,
        events,
        catalogue,
        like_rating=args.like_rating,
        click_rating=args.click_rating,
        min_interactions=args.min_interactions,
        include_simulated=args.include_simulated,
    )
    out = settings.processed_dir / "interactions.parquet"
    df.to_parquet(out, index=False)
    n_visitors = df.loc[df["user_id"] >= VISITOR_ID_BASE, "user_id"].nunique()
    log.info("wrote %d interactions (%d from %d visitors) to %s", len(df), len(df) - len(ratings), n_visitors, out)


if __name__ == "__main__":
    main()
