import json

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from scipy import sparse

from kagami.api import create_app
from kagami.embeddings import FakeEmbedder
from kagami.recsys import hybrid
from kagami.recsys.als import AlsModel, AlsParams
from kagami.recsys.content import ContentFeatures, build, describe, meta_block
from kagami.recsys.evaluate import SplitConfig
from kagami.recsys.two_tower import TwoTowerModel, TwoTowerParams, interactions, train
from kagami.store import NumpyStore
from tests.scene_fixtures import anime_frame, build_index
from tests.test_recsys import taste_groups

GROUPS = {0: [1, 2, 3, 4, 5, 6, 7, 8, 9], 1: [11, 12, 13, 14, 15, 16, 17, 18, 19], 2: [100, 101]}
COLD = (9, 19)  # in the catalogue, never rated
ALS = AlsParams(factors=4, regularization=0.1, iterations=20)
TT = TwoTowerParams(dim=8, hidden=32, epochs=40, batch=64, lr=0.01, temperature=0.1, dropout=0.0)
RANKER = hybrid.RankerParams(candidates=6, n_estimators=20, min_child_samples=2, ranker_users=60, cold_frac=0.12)


def features(seed: int = 0) -> ContentFeatures:
    """Group membership is visible in the 'image' block (with noise), so content alone can tell the groups apart."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(a for g in GROUPS.values() for a in g))
    group = np.array([next(g for g, items in GROUPS.items() if a in items) for a in ids])
    image = np.eye(3, dtype=np.float32)[group] + rng.normal(0, 0.1, (len(ids), 3)).astype(np.float32)
    meta_cols = ["genre:A", "genre:B", "log_popularity", "score", "year"]
    meta = np.column_stack([group == 0, group == 1, group == 2, np.zeros(len(ids)), np.zeros(len(ids))])
    matrix = np.hstack([image, meta]).astype(np.float32)
    return ContentFeatures(ids, matrix, {"image": [0, 3], "meta": [3, 8]}, {"meta_columns": meta_cols})


@pytest.fixture(scope="module")
def parts():
    df, cf = taste_groups(), features()
    tt = train(interactions(df, cf, "rating").matrix, cf, TT)
    metrics, booster = hybrid.evaluate(df, cf, ALS, TT, SplitConfig(max_test_users=60), RANKER)
    return df, cf, tt, metrics, booster


@pytest.fixture(scope="module")
def model(parts, tmp_path_factory):
    df, cf, tt, _, booster = parts
    root = tmp_path_factory.mktemp("data")
    AlsModel.train(df, ALS).save(root / "models" / "als")
    tt.save(root / "models" / "two_tower")
    hybrid.save_ranker(booster, RANKER, root / "models" / "ranker")
    cf.save(root / "features" / "content")
    return root, hybrid.HybridModel.load(root)


def test_content_build_blocks():
    anime = anime_frame()
    scenes = pd.DataFrame({"anime_id": [1, 1, 3, 99]})
    emb = np.array([[1, 0], [0, 1], [3, 4], [9, 9]], np.float32)
    text = np.ones((3, 4), np.float32)
    cf = build(anime, scenes, emb, text, n_tags=5)
    assert list(cf.anime_ids) == [1, 2, 3]
    np.testing.assert_allclose(cf.block("image"), [[0.7071, 0.7071], [0, 0], [0.6, 0.8]], atol=1e-4)
    assert cf.block("text").shape == (3, 4)
    cols = cf.manifest["meta_columns"]
    assert cf.block("meta")[1, cols.index("genre:Slice of Life")] == 1 and cols[-3:] == [
        "year",
        "log_popularity",
        "score",
    ]
    gaps = anime.assign(
        season_year=pd.array([2001, 2002, None], dtype="Int64"), average_score=pd.array([70, 71, None], dtype="Int64")
    )
    meta, _ = meta_block(gaps, 5)  # nullable ints with fractional medians (2001.5, 70.5)
    np.testing.assert_allclose(meta[2, [-3, -1]], [0.075, 0.05])
    row = anime.assign(synopsis="A <i>blade</i> story. (Source: AniList)").iloc[0]
    assert describe(row) == "Crimson Blade. Genres: Action. A blade story."


def test_two_tower_learns_groups_and_scores_cold_shows(parts, tmp_path):
    _, _, tt, _, _ = parts
    likes = tt.liked_vector([1, 2, 3])
    scores = tt.scores(likes)[0]
    pos = {a: i for i, a in enumerate(tt.anime_ids)}
    assert scores[pos[9]] > max(scores[pos[a]] for a in GROUPS[1])  # never rated, but looks like group 0
    tt.save(tmp_path)
    np.testing.assert_allclose(TwoTowerModel.load(tmp_path).scores(likes), tt.scores(likes), atol=1e-6)


def test_two_tower_numpy_user_tower_matches_training_pooling(parts):
    _, _, tt, _, _ = parts
    x = sparse.csr_matrix(tt.liked_vector([11, 12]))
    u = tt.user_vectors(x)
    assert u.shape == (1, TT.dim) and np.isclose(np.linalg.norm(u), 1, atol=1e-5)


def test_candidate_features_respect_seen_allowed_and_unknown():
    stats = hybrid.ItemStats(np.ones(4), np.zeros(4), np.zeros(4), np.zeros(4), np.eye(4, 2, dtype=np.float32))
    als = np.array([[0.9, 0.8, np.nan, 0.1]], np.float32)
    tt = np.array([[0.1, 0.2, 0.9, 0.3]], np.float32)
    inputs = sparse.csr_matrix(np.array([[1, 0, 0, 0]], np.float32))
    allowed = np.array([True, True, True, False])
    rows, cols, x = hybrid.candidate_features(als, tt, inputs, stats, 1, allowed)
    assert sorted(cols) == [1, 2]  # top ALS (1, since 0 is seen) and top two-tower (2); 3 is not allowed
    assert np.isnan(x[list(cols).index(2), hybrid.FEATURES.index("als_score")])
    assert x.shape == (2, len(hybrid.FEATURES))


def test_cold_slots():
    warm = np.array([[5.0, 4, 3, 2, 1, 0, 9, 8]])
    cold = np.array([[0, 0, 0, 0, 0, 0, 1, 2]])
    cold_mask = np.array([0, 0, 0, 0, 0, 0, 1, 1], bool)
    blocked = np.array([[0, 1, 0, 0, 0, 0, 0, 0]], bool)
    scores = hybrid.with_cold_slots(warm, cold, cold_mask, 1, blocked)
    order = [int(i) for i in np.argsort(-scores[0]) if np.isfinite(scores[0, i])]
    assert order == [0, 2, 3, 4, 7, 5, 6]  # 7 is the best cold show; 1 is blocked; 6 falls back after warm shows
    assert np.isneginf(scores[0, 1])


def test_evaluate_reports_warm_cold_and_mixed_views(parts):
    *_, metrics, _ = parts
    assert set(metrics["warm"]) >= {"popularity", "als", "two_tower", "hybrid", "n_users"}
    assert set(metrics["cold"]) >= {"popularity", "two_tower", "hybrid", "n_users"} and "als" not in metrics["cold"]
    assert set(metrics["mixed"]) >= {"als", "hybrid", "hybrid_slots", "n_users"}
    assert metrics["provenance"]["n_cold_shows"] == 2 and metrics["provenance"]["n_unrated_shows"] == 2  # 9, 19
    assert metrics["warm"]["hybrid"]["recall_at_20"] > metrics["warm"]["popularity"]["recall_at_20"] - 1e-9
    assert np.isclose(sum(metrics["feature_gain"].values()), 1, atol=1e-3)
    flat = hybrid.gated(metrics)
    assert "lift.warm.hybrid_vs_als.ndcg_at_20" in flat and "lift.mixed.hybrid_slots_vs_als.ndcg_at_20" in flat


def test_gate(parts):
    *_, metrics, _ = parts
    flat = hybrid.gated(metrics)
    th = {"minimum": {"warm.hybrid.ndcg_at_20": 0.0}, "regression_tolerance": 0.01}
    assert hybrid.check(metrics, th, metrics, []) == []
    th["minimum"]["warm.hybrid.ndcg_at_20"] = flat["warm.hybrid.ndcg_at_20"] + 0.1
    assert any("below the threshold" in f for f in hybrid.check(metrics, th, None, []))
    better = json.loads(json.dumps(metrics))
    better["warm"]["hybrid"]["ndcg_at_20"] += 0.5
    th["minimum"]["warm.hybrid.ndcg_at_20"] = 0.0
    assert any("regressed" in f for f in hybrid.check(metrics, th, better, []))


def test_hybrid_model_recommends_and_falls_back(model):
    _, m = model
    recs, known = m.recommend([1, 2, 3], k=5)
    ids = [a for a, _ in recs]
    assert known == 3 and not {1, 2, 3} & set(ids) and len(ids) == 5
    assert sum(a in GROUPS[0] for a in ids[:3]) >= 2
    assert ids[4] in COLD and not set(ids[:4]) & set(COLD)  # the 5th slot goes to the best never-rated show
    recs, known = m.recommend([9], k=3, exclude=[1])  # liked only a show nobody rated: content still works
    assert known == 1 and 9 not in [a for a, _ in recs] and 1 not in [a for a, _ in recs]
    recs, known = m.recommend([], k=2)
    assert known == 0 and len(recs) == 2
    assert m.similar(19, 3) and m.similar_source(19) == "content" and m.similar_source(11) == "als"
    assert m.similar(12345, 3) is None


def test_load_rejects_mismatched_catalogues(parts, model, tmp_path):
    import shutil

    root, _ = model
    stale = tmp_path / "data"
    shutil.copytree(root, stale)
    cf = parts[1]
    keep = cf.anime_ids != 101
    ContentFeatures(cf.anime_ids[keep], cf.matrix[keep], cf.blocks, cf.manifest).save(stale / "features" / "content")
    with pytest.raises(ValueError, match="different catalogues"):
        hybrid.HybridModel.load(stale)
    cf.save(stale / "features" / "content")
    df = taste_groups()
    AlsModel.train(pd.concat([df, df.head(3).assign(anime_id=555)]), ALS).save(stale / "models" / "als")
    with pytest.raises(ValueError, match="different catalogues"):  # ALS knows a show the catalogue dropped
        hybrid.HybridModel.load(stale)


def test_api_serves_hybrid(model, tmp_path, monkeypatch):
    from kagami import api

    root, _ = model
    monkeypatch.setattr(api.settings, "data_dir", root)
    c = TestClient(create_app(NumpyStore(build_index(tmp_path)), FakeEmbedder()))
    body = c.post("/recommend", json={"liked": [1], "k": 2}).json()
    assert body["model"] == "hybrid" and body["known"] == 1
    assert c.post("/recommend", json={"liked": []}).json()["model"] == "popularity"
    assert c.get("/recommend/similar/1").json()["model"] == "als"
    assert c.get("/recommend/similar/777").status_code == 404


def test_ab_test_serves_each_arm_its_model(model, tmp_path, monkeypatch):
    from kagami import api
    from kagami.events import LocalSink, export
    from kagami.experiments import assign

    root, _ = model
    monkeypatch.setattr(api.settings, "data_dir", root)
    sink = LocalSink(tmp_path / "events")
    c = TestClient(create_app(NumpyStore(build_index(tmp_path)), FakeEmbedder(), sink=sink))
    visitors = {assign(f"visitor-{i:04d}", "recs-hybrid-vs-als", 0.5): f"visitor-{i:04d}" for i in range(20)}
    for arm, visitor in visitors.items():
        body = c.post("/recommend", json={"liked": [1], "k": 2, "visitor_id": visitor}).json()
        assert body["variant"] == arm and body["model"] == arm and body["experiment"] == "recs-hybrid-vs-als"
    # no visitor id: no experiment, the served model
    assert c.post("/recommend", json={"liked": [1], "k": 2}).json()["variant"] is None
    monkeypatch.setattr(api.settings, "recs_experiment", "")
    assert c.post("/recommend", json={"liked": [1], "k": 2, "visitor_id": visitors["als"]}).json()["model"] == "hybrid"
    df = export(tmp_path / "e.parquet", str(sink.directory))
    assert sorted(df["variant"].dropna()) == ["als", "hybrid"]


def test_content_features_must_match_the_index(tmp_path):
    def lock(content_index: str) -> object:
        stages = {
            "index_scenes": {"outs": [{"path": "data/index", "md5": "new.dir"}]},
            "content_features": {"deps": [{"path": "data/index", "md5": content_index}]},
        }
        (tmp_path / "dvc.lock").write_text(yaml.safe_dump({"stages": stages}))
        return tmp_path / "dvc.lock"

    assert hybrid.content_failures(lock("new.dir")) == []
    assert "different data/index" in hybrid.content_failures(lock("old.dir"))[0]


def test_committed_metrics_pass_the_gate():
    metrics = json.loads(hybrid.METRICS.read_text())
    baseline = json.loads(hybrid.BASELINE.read_text())
    thresholds = yaml.safe_load(hybrid.THRESHOLDS.read_text())
    failures = hybrid.lock_failures() + hybrid.hybrid_params_failures(metrics)
    assert hybrid.check(metrics, thresholds, baseline, failures) == []
