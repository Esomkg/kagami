import json

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from scipy import sparse

from kagami.api import create_app
from kagami.embeddings import FakeEmbedder
from kagami.recsys import evaluate as rec_eval
from kagami.recsys.als import AlsModel, AlsParams, Interactions, weights
from kagami.recsys.ratings import build, mal_to_anime_id
from kagami.schemas import RatingSchema
from kagami.store import NumpyStore
from tests.scene_fixtures import build_index

PARAMS = AlsParams(factors=4, regularization=0.1, alpha=10.0, iterations=20, seed=0)


def taste_groups(n_users: int = 300, seed: int = 0) -> pd.DataFrame:
    """Two taste groups: users rate a random 60% of their group's shows high and nothing of the other group's,
    and everyone has seen the two blockbusters (100, 101)."""
    rng = np.random.default_rng(seed)
    groups = {0: [1, 2, 3, 4, 5, 6, 7, 8], 1: [11, 12, 13, 14, 15, 16, 17, 18]}
    rows = []
    for u in range(1, n_users + 1):
        shows = groups[u % 2]
        for a in rng.choice(shows, size=5, replace=False):
            rows.append((u, int(a), int(rng.integers(8, 11))))
        rows += [(u, 100, 7), (u, 101, 6)]
    return pd.DataFrame(rows, columns=["user_id", "anime_id", "rating"])


@pytest.fixture(scope="module")
def model() -> AlsModel:
    return AlsModel.train(taste_groups(), PARAMS)


def test_build_maps_dedupes_and_samples():
    source = pd.DataFrame(
        {
            "animeID": [1, 2, 3, 4],
            "mal_url": [f"https://myanimelist.net/anime/{m}" for m in (10, 20, 20, 99)],
        }
    )
    catalogue = pd.DataFrame({"anime_id": [501, 502], "mal_id": pd.array([10, 20], dtype="Int64")})
    id_map = mal_to_anime_id(source, catalogue)
    assert id_map == {1: 501, 2: 502, 3: 502}  # MAL 99 isn't in the catalogue
    ratings = np.array(
        [
            [1, 1, 9],
            [1, 2, 7],
            [1, 3, 8],  # same show as animeID 2: kept once, so user 1 has 2 shows
            [2, 1, 10],
            [2, 2, 0],
            [2, 4, 5],  # not in the catalogue
            [3, 1, 6],
        ],
        dtype=np.int32,
    )
    df = build(ratings, id_map, n_users=10, min_ratings=2)
    RatingSchema.validate(df)
    assert set(df["user_id"]) == {1, 2}  # user 3 has one catalogue show
    assert len(df[df.user_id == 1]) == 2 and set(df["anime_id"]) == {501, 502}
    assert len(build(ratings, id_map, n_users=1, min_ratings=2)["user_id"].unique()) == 1


def test_weights():
    assert weights(np.array([0, 5, 10]), "rating").tolist() == [0.5, 0.5, 1.0]
    assert weights(np.array([0, 5, 10]), "binary").tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        weights(np.array([1]), "nope")


def test_recommends_within_taste_group(model):
    recs, known = model.recommend([1, 2], k=4)
    assert known == 2
    ids = [a for a, _ in recs]
    assert 1 not in ids and 2 not in ids
    assert set(ids) <= {3, 4, 5, 6, 7, 8, 100, 101}
    assert sum(a in {3, 4, 5, 6, 7, 8} for a in ids) >= 3
    other, _ = model.recommend([11, 12], k=4, exclude=[13])
    assert 13 not in [a for a, _ in other] and sum(a > 10 and a < 100 for a, _ in other) >= 3


def test_unknown_likes_fall_back_to_popularity(model):
    recs, known = model.recommend([999], k=2)
    assert known == 0 and {a for a, _ in recs} == {100, 101}


def test_similar(model):
    sims = model.similar(3, k=5)
    assert 3 not in [a for a, _ in sims] and sum(a in {1, 2, 4, 5, 6, 7, 8} for a, _ in sims) >= 4
    assert model.similar(999, k=5) is None


def test_fold_in_matches_implicit():
    from implicit.cpu.als import AlternatingLeastSquares

    inter = Interactions.from_ratings(taste_groups(), "rating")
    ref = AlternatingLeastSquares(factors=8, regularization=0.1, alpha=10.0, iterations=5, random_state=0)
    ref.fit(inter.matrix, show_progress=False)
    m = AlsModel(inter.anime_ids, ref.item_factors, np.ones(len(inter.anime_ids)), PARAMS)
    row = inter.matrix[7]
    ours = m.fold_in(row.indices, row.data)
    theirs = ref.recalculate_user(0, sparse.csr_matrix(row))
    np.testing.assert_allclose(ours, np.asarray(theirs).ravel(), rtol=1e-3, atol=1e-4)


def test_save_load_roundtrip(model, tmp_path):
    model.save(tmp_path)
    loaded = AlsModel.load(tmp_path)
    assert loaded.params == model.params
    assert loaded.recommend([1, 2], k=4) == model.recommend([1, 2], k=4)


def test_split_holds_out_liked_shows():
    df = taste_groups()
    cfg = rec_eval.SplitConfig(like_threshold=8, test_frac=0.2, min_liked=5, max_test_users=100)
    train, test = rec_eval.split(df, cfg)
    assert len(train) + len(test) == len(df) and test["rating"].min() >= 8
    assert test["user_id"].nunique() == 100 and test.groupby("user_id").size().min() == 1
    assert train.merge(test, on=["user_id", "anime_id"]).empty


def test_evaluate_beats_popularity():
    cfg = rec_eval.SplitConfig(like_threshold=8, test_frac=0.4, min_liked=5, max_test_users=200)
    m = rec_eval.run(taste_groups(), PARAMS, cfg, catalogue_size=20)
    assert m["als"]["ndcg_at_20"] > m["popularity"]["ndcg_at_20"]
    assert rec_eval.gated(m)["lift.ndcg_at_20"] > 1
    assert m["provenance"]["catalogue_reachable"] == 0.9  # 18 rated shows of 20


def _metrics(als_ndcg=0.4, pop_ndcg=0.2):
    row = {"recall_at_20": 0.5, "ndcg_at_20": als_ndcg, "hit_rate_at_20": 0.9, "coverage_at_20": 0.5}
    return {
        "als": row,
        "popularity": {**row, "ndcg_at_20": pop_ndcg},
        "params": {"factors": 64},
        "provenance": {"n_ratings": 1, "n_users": 1, "n_shows": 1, "n_test_users": 1},
    }


def test_check():
    th = {"minimum": {"als.ndcg_at_20": 0.3, "lift.ndcg_at_20": 1.5}, "regression_tolerance": 0.03}
    assert rec_eval.check(_metrics(), th, _metrics(), []) == []
    assert any("below" in f for f in rec_eval.check(_metrics(0.25), th, None, []))
    assert any("lift.ndcg_at_20" in f for f in rec_eval.check(_metrics(0.35, 0.3), th, None, []))
    assert any("regressed" in f for f in rec_eval.check(_metrics(0.35), th, _metrics(0.4), []))
    assert any("not a number" in f for f in rec_eval.check(_metrics(float("nan")), th, None, []))
    assert "stale" in rec_eval.check(_metrics(), th, None, ["stale"])
    assert "Gate: passed" in rec_eval.report(_metrics(), None, [])


def test_params_failures(tmp_path):
    params, lock = tmp_path / "params.yaml", tmp_path / "dvc.lock"
    configured = {"ratings": {"users": 10}, "als": {"factors": 64}, "recs_eval": {"test_frac": 0.2}}
    params.write_text(yaml.safe_dump(configured))
    fresh = {"params": {"factors": 64, "seed": 0}, "split": {"test_frac": 0.2}}

    def locked(ratings_users=10, factors=64):
        stages = {
            "ingest_ratings": {"params": {"params.yaml": {"ratings.users": ratings_users}}},  # dvc's dotted form
            "train_als": {"params": {"params.yaml": {"als": {"factors": factors}}}},  # and its nested form
        }
        lock.write_text(yaml.safe_dump({"stages": stages}))

    locked()
    assert rec_eval.params_failures(fresh, params, lock) == []
    assert rec_eval.params_failures({**fresh, "params": {"factors": 32}}, params, lock)
    assert rec_eval.params_failures({**fresh, "split": {"test_frac": 0.5}}, params, lock)
    locked(factors=32)
    assert any("`train_als`" in f for f in rec_eval.params_failures(fresh, params, lock))
    locked(ratings_users=5)
    assert any("`ingest_ratings`" in f for f in rec_eval.params_failures(fresh, params, lock))


def test_committed_metrics_pass_the_gate():
    metrics = json.loads(rec_eval.METRICS.read_text())
    baseline = json.loads(rec_eval.BASELINE.read_text())
    thresholds = yaml.safe_load(rec_eval.THRESHOLDS.read_text())
    failures = rec_eval.lock_failures() + rec_eval.params_failures(metrics)
    assert rec_eval.check(metrics, thresholds, baseline, failures) == []


@pytest.fixture
def client(tmp_path):
    rows = [(u, a, 9) for u in range(1, 41) for a in ((1, 2) if u % 2 else (3,))] + [(u, 3, 6) for u in (1, 3)]
    m = AlsModel.train(pd.DataFrame(rows, columns=["user_id", "anime_id", "rating"]), PARAMS)
    return TestClient(create_app(NumpyStore(build_index(tmp_path)), FakeEmbedder(), recommender=m))


def test_recommend_endpoint(client):
    body = client.post("/recommend", json={"liked": [1], "k": 5}).json()
    assert body["known"] == 1 and body["fallback"] is None
    assert body["results"][0]["anime"]["anime_id"] == 2 and 1 not in [r["anime"]["anime_id"] for r in body["results"]]
    cold = client.post("/recommend", json={"liked": [], "k": 1}).json()
    assert cold["fallback"] == "popularity" and cold["count"] == 1
    assert client.post("/recommend", json={"liked": [1], "k": 0}).status_code == 422
    assert client.post("/recommend", json={"liked": [-1]}).status_code == 422


def test_recommend_similar_endpoint(client):
    body = client.get("/recommend/similar/1", params={"k": 2}).json()
    assert body["results"][0]["anime"]["title"] == "Forest Song"
    assert client.get("/recommend/similar/404").status_code == 404


def test_recommend_without_model_then_after_training(tmp_path, monkeypatch, model):
    from kagami import api

    monkeypatch.setattr(api.settings, "data_dir", tmp_path)
    c = TestClient(create_app(NumpyStore(build_index(tmp_path)), FakeEmbedder()))
    assert c.post("/recommend", json={"liked": [1]}).status_code == 503
    model.save(api.settings.recs_model_dir)
    assert c.post("/recommend", json={"liked": [1]}).status_code == 200
