import json

import numpy as np
import pandas as pd

from kagami.events import record, to_frame
from kagami.recsys.interactions import VISITOR_ID_BASE, build, visitor_user_id

KW = {"like_rating": 10, "click_rating": 7, "min_interactions": 2}


def _events(rows):
    return to_frame(json.dumps(r) for r in rows)


def test_visitor_events_become_ratings():
    ratings = pd.DataFrame({"user_id": [1, 1], "anime_id": [10, 11], "rating": [9, 6]})
    events = _events(
        [
            record("visitor-aaaa", {"type": "click", "anime_id": 10}),
            record("visitor-aaaa", {"type": "like", "anime_id": 10}),  # like beats click
            record("visitor-aaaa", {"type": "click", "anime_id": 11}),
            record("visitor-aaaa", {"type": "click", "anime_id": 12}),
            record("visitor-aaaa", {"type": "like", "anime_id": 12}),
            record("visitor-aaaa", {"type": "unlike", "anime_id": 12}),  # unliked: dropped, click included
            record("visitor-aaaa", {"type": "click", "anime_id": 999}),  # not in the catalogue
            record("visitor-bbbb", {"type": "like", "anime_id": 10}),  # only one interaction
            record("sim-000001", {"type": "like", "anime_id": 10}),
            record("sim-000001", {"type": "like", "anime_id": 11}),
            record("visitor-aaaa", {"type": "search", "query": "x"}),
        ]
    )
    df = build(ratings, events, np.array([10, 11, 12]), **KW)
    visitors = df[df["user_id"] >= VISITOR_ID_BASE]
    assert set(visitors["user_id"]) == {visitor_user_id("visitor-aaaa")}
    assert visitors.set_index("anime_id")["rating"].to_dict() == {10: 10, 11: 7}
    assert len(df) == 4
    with_sim = build(ratings, events, np.array([10, 11, 12]), include_simulated=True, **KW)
    assert visitor_user_id("sim-000001") in set(with_sim["user_id"])


def test_no_events_leaves_ratings_unchanged():
    ratings = pd.DataFrame({"user_id": [2, 1], "anime_id": [10, 11], "rating": [9, 6]})
    df = build(ratings, _events([]), np.array([10, 11]), **KW)
    pd.testing.assert_frame_equal(df, ratings.sort_values(["user_id", "anime_id"], ignore_index=True))


def test_max_interactions_caps_each_visitor_to_most_recent():
    ratings = pd.DataFrame({"user_id": [1], "anime_id": [10], "rating": [9]})
    rows = []
    for i, aid in enumerate([10, 11, 12, 13, 14]):
        r = record("visitor-flood", {"type": "like", "anime_id": aid})
        r["ts"] = f"2026-12-01T00:00:0{i}+00:00"
        rows.append(r)
    df = build(ratings, _events(rows), np.array([10, 11, 12, 13, 14]), max_interactions=3, **KW)
    visitors = df[df["user_id"] >= VISITOR_ID_BASE]
    assert sorted(visitors["anime_id"].tolist()) == [12, 13, 14]


def test_max_visitor_share_caps_per_item_and_total_visitors():
    # 20 MAL users rate anime 10 and 11; anime 12 has 0 MAL ratings (cold/obscure target for shilling)
    ratings = pd.DataFrame(
        [(u, a, 9) for u in range(1, 21) for a in (10, 11)],
        columns=["user_id", "anime_id", "rating"],
    )
    rows = []
    for i in range(10):
        for a in (10, 11, 12):
            r = record(f"visitor-{i:04d}", {"type": "like", "anime_id": a})
            r["ts"] = f"2026-12-01T00:00:{i:02d}+00:00"
            rows.append(r)
    df = build(ratings, _events(rows), np.array([10, 11, 12]), max_visitor_share=0.1, min_item_cap=0, **KW)
    visitors = df[df["user_id"] >= VISITOR_ID_BASE]
    # Unrated show 12 gets 0 visitor rows; shows 10 and 11 get at most floor(20 * 0.1) = 2 each; total <= 4
    assert 12 not in set(visitors["anime_id"])
    assert (visitors.groupby("anime_id").size() <= 2).all()
    assert len(visitors) <= 4
    # Most recent visitors (8 and 9) are kept
    assert set(visitors["user_id"]) == {visitor_user_id("visitor-0008"), visitor_user_id("visitor-0009")}
    # Zero share disables visitor rows completely
    disabled = build(ratings, _events(rows), np.array([10, 11, 12]), max_visitor_share=0.0, min_item_cap=0, **KW)
    assert (disabled["user_id"] < VISITOR_ID_BASE).all()


def test_visitor_likes_on_unrated_shows_survive_the_share_cap():
    ratings = pd.DataFrame(
        [(u, a, 9) for u in range(1, 51) for a in (10, 11)], columns=["user_id", "anime_id", "rating"]
    )
    events = _events([record("visitor-aaaa", {"type": "like", "anime_id": a}) for a in (10, 12)])  # 12: no MAL ratings
    df = build(ratings, events, np.array([10, 11, 12]), max_visitor_share=0.05, **KW)
    visitors = df[df["user_id"] == visitor_user_id("visitor-aaaa")]
    assert set(visitors["anime_id"]) == {10, 12}
