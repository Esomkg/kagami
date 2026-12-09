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
