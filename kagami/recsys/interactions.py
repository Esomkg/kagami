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


MIN_ITEM_CAP = 20  # visitor rows always allowed per show, whatever its MAL rating count


def visitor_user_id(visitor_id: str) -> int:
    return VISITOR_ID_BASE + int.from_bytes(hashlib.sha256(visitor_id.encode()).digest()[:5], "big")


def _visitor_ratings_with_ts(
    events: pd.DataFrame,
    catalogue: np.ndarray,
    like_rating: int,
    click_rating: int,
    min_interactions: int,
    include_simulated: bool = False,
    max_interactions: int | None = None,
) -> pd.DataFrame:
    ev = events[events["type"].isin(["like", "unlike", "click"]) & events["anime_id"].notna()]
    if not include_simulated:
        ev = ev[~ev["visitor_id"].str.startswith("sim-")]
    ev = ev[ev["anime_id"].astype("int64").isin(catalogue)].sort_values("ts", kind="stable")
    liked: dict[tuple[str, int], bool] = {}
    clicked: set[tuple[str, int]] = set()
    last_ts: dict[tuple[str, int], pd.Timestamp] = {}
    for visitor, kind, anime, ts in zip(
        ev["visitor_id"], ev["type"], ev["anime_id"].astype("int64"), ev["ts"], strict=True
    ):
        key = (visitor, int(anime))
        last_ts[key] = ts
        if kind == "click":
            clicked.add(key)
        else:
            liked[key] = kind == "like"
    # an unlike is the only negative signal we get: it drops the show, clicks included
    ratings = {key: click_rating for key in clicked if liked.get(key, True)}
    ratings.update({key: like_rating for key, on in liked.items() if on})
    df = pd.DataFrame(
        [(v, a, r, last_ts[(v, a)]) for (v, a), r in ratings.items()],
        columns=["visitor_id", "anime_id", "rating", "ts"],
    ).astype({"anime_id": "int64", "rating": "int64"})
    if max_interactions is not None and not df.empty:
        df = (
            df.sort_values(["ts", "anime_id"], ascending=[False, True], kind="stable")
            .groupby("visitor_id", sort=False)
            .head(max_interactions)
        )
    counts = df.groupby("visitor_id")["anime_id"].transform("size")
    df = df[counts >= min_interactions]
    df.insert(0, "user_id", df.pop("visitor_id").map(visitor_user_id).astype("int64"))
    return df


def visitor_ratings(
    events: pd.DataFrame,
    catalogue: np.ndarray,
    like_rating: int,
    click_rating: int,
    min_interactions: int,
    include_simulated: bool = False,
    max_interactions: int | None = None,
) -> pd.DataFrame:
    df = _visitor_ratings_with_ts(
        events,
        catalogue,
        like_rating=like_rating,
        click_rating=click_rating,
        min_interactions=min_interactions,
        include_simulated=include_simulated,
        max_interactions=max_interactions,
    )
    return df[["user_id", "anime_id", "rating"]]


def _cap_visitor_share(
    visitors: pd.DataFrame,
    ratings: pd.DataFrame,
    max_visitor_share: float,
    min_interactions: int,
    min_item_cap: int = MIN_ITEM_CAP,
) -> pd.DataFrame:
    if visitors.empty:
        return visitors
    if max_visitor_share <= 0:
        return visitors.iloc[0:0]
    ordered = visitors.sort_values(["ts", "user_id", "anime_id"], ascending=[False, True, True], kind="stable")
    # Cap per-anime visitor rows to a share of its curated MAL ratings (limits targeted shilling on obscure shows)
    mal_per_item = ratings.groupby("anime_id").size()
    # with a floor, so shows with few or no MAL ratings (cold start) can still learn from visitors
    item_cap = (
        (ordered["anime_id"].map(mal_per_item).fillna(0) * max_visitor_share).astype("int64").clip(lower=min_item_cap)
    )
    item_rank = ordered.groupby("anime_id", sort=False).cumcount()
    capped = ordered[item_rank < item_cap]
    # Cap total visitor rows to a share of the curated MAL dataset (limits bulk Sybil floods)
    capped = capped.head(int(len(ratings) * max_visitor_share))
    counts = capped.groupby("user_id")["anime_id"].transform("size")
    return capped[counts >= min_interactions]


def build(
    ratings: pd.DataFrame,
    events: pd.DataFrame,
    catalogue: np.ndarray,
    *,
    max_visitor_share: float | None = None,
    min_item_cap: int = MIN_ITEM_CAP,
    **kwargs,
) -> pd.DataFrame:
    visitors = _visitor_ratings_with_ts(events, catalogue, **kwargs)
    if max_visitor_share is not None:
        visitors = _cap_visitor_share(visitors, ratings, max_visitor_share, kwargs["min_interactions"], min_item_cap)
    df = pd.concat([ratings, visitors[["user_id", "anime_id", "rating"]]], ignore_index=True)
    return RatingSchema.validate(df.sort_values(["user_id", "anime_id"], ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--like-rating", type=int, default=10)
    parser.add_argument("--click-rating", type=int, default=7)
    parser.add_argument("--min-interactions", type=int, default=2)
    parser.add_argument("--max-interactions", type=int, default=50)
    parser.add_argument("--max-visitor-share", type=float, default=0.05)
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
        max_interactions=args.max_interactions,
        max_visitor_share=args.max_visitor_share,
        include_simulated=args.include_simulated,
    )
    out = settings.processed_dir / "interactions.parquet"
    df.to_parquet(out, index=False)
    n_visitors = df.loc[df["user_id"] >= VISITOR_ID_BASE, "user_id"].nunique()
    log.info("wrote %d interactions (%d from %d visitors) to %s", len(df), len(df) - len(ratings), n_visitors, out)


if __name__ == "__main__":
    main()
