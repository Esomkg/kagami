"""Replay MyAnimeList users against a running Kagami API to exercise events, the A/B test and online features.

    KAGAMI_EVENTS_RATE_LIMIT=0 KAGAMI_EVENTS_MAX_VISITORS_PER_IP=0 uvicorn kagami.api:app --port 8080
    python -m kagami.simulate --api http://localhost:8080 --visitors 400

Each simulated visitor is a MyAnimeList user with at least 15 liked shows. By default they are users the models
never saw (sampled from the full dataset, minus the training sample); `--population train` replays training users.
They like 5 of their shows, ask /recommend for "For you" (which assigns their A/B arm and logs the exposure), then
click recommendations that are among their other liked shows (with a position-decaying probability) plus a little
random noise, and run a couple of searches.
Their ids start "sim-" so retraining leaves them out (they would leak eval users' held-out shows).
"""

from __future__ import annotations

import argparse
import logging
import uuid
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yaml

from kagami.config import settings

log = logging.getLogger("kagami.simulate")


def visitors(ratings: pd.DataFrame, n: int, seed: int, min_liked: int = 15) -> list[np.ndarray]:
    liked = ratings[ratings["rating"] >= 8]
    counts = liked.groupby("user_id").size()
    users = np.random.default_rng(seed).choice(counts[counts >= min_liked].index, size=n, replace=False)
    by_user = liked[liked["user_id"].isin(users)].groupby("user_id")["anime_id"].apply(np.array)
    return [by_user[u] for u in users]


def unseen_ratings(n: int, seed: int) -> pd.DataFrame:
    """Ratings of about `n` MyAnimeList users who are not in the training sample."""
    from kagami.recsys.ratings import build, download, mal_to_anime_id

    paths = download(settings.data_dir / "cache" / "ratings")
    catalogue = pd.read_parquet(settings.processed_dir / "anime.parquet", columns=["anime_id", "mal_id"])
    id_map = mal_to_anime_id(pd.read_csv(paths["animes.csv"], usecols=["animeID", "mal_url"]), catalogue)
    trained = pd.read_parquet(settings.processed_dir / "ratings.parquet", columns=["user_id"])["user_id"].unique()
    df = build(np.load(paths["ratings.npy"], mmap_mode="r"), id_map, n_users=3 * n, min_ratings=15, seed=seed + 1)
    return df[~df["user_id"].isin(trained)]


def run(
    api: str, n: int, seed: int, population: str = "unseen", k: int = 18, click_p: float = 0.7, noise_p: float = 0.01
) -> dict:
    rng = np.random.default_rng(seed)
    if population == "unseen":
        ratings = unseen_ratings(n, seed)
    else:
        ratings = pd.read_parquet(settings.processed_dir / "ratings.parquet")
    queries = [q["q"] for q in yaml.safe_load(Path("evals/search_queries.yaml").read_text())["queries"]]
    stats = {"visitors": 0, "clicks": 0, "arms": {}}
    with httpx.Client(base_url=api.rstrip("/"), timeout=30) as client:
        for shows in visitors(ratings, n, seed):
            visitor = f"sim-{uuid.UUID(int=int(rng.integers(0, 2**63)))}"
            rng.shuffle(shows)
            seeds, held_out = shows[:5].tolist(), set(shows[5:].tolist())
            events = [{"type": "like", "surface": "drawer", "anime_id": a} for a in seeds]
            for q in rng.choice(queries, size=2, replace=False):
                events.append({"type": "search", "surface": "search", "query": str(q), "mode": "text", "results": 24})
            r = client.post("/recommend", json={"liked": seeds, "k": k, "visitor_id": visitor})
            r.raise_for_status()
            body = r.json()
            for pos, rec in enumerate(body["results"]):
                anime = rec["anime"]["anime_id"]
                p = click_p / (1 + pos / 6) if anime in held_out else noise_p
                if rng.random() < p:
                    events.append(
                        {
                            "type": "click",
                            "surface": "for_you",
                            "anime_id": anime,
                            "position": pos,
                            "request_id": body["request_id"],
                        }
                    )
                    stats["clicks"] += 1
            ev_resp = client.post("/events", json={"visitor_id": visitor, "events": events})
            if ev_resp.status_code == 429:
                raise RuntimeError(
                    "/events rate-limited the simulator; start the local API with "
                    "KAGAMI_EVENTS_RATE_LIMIT=0 KAGAMI_EVENTS_MAX_VISITORS_PER_IP=0"
                )
            ev_resp.raise_for_status()
            stats["visitors"] += 1
            arm = body.get("variant") or body["model"]
            stats["arms"][arm] = stats["arms"].get(arm, 0) + 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--visitors", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population", choices=["unseen", "train"], default="unseen")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log.info("simulated %s", run(args.api, args.visitors, args.seed, args.population))


if __name__ == "__main__":
    main()
