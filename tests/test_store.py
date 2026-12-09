import os

import numpy as np
import pytest

from kagami.embeddings import FakeEmbedder
from kagami.store import NumpyStore, PgVectorStore, SceneIndex, SearchFilters, collapse_per_anime
from tests.scene_fixtures import build_index

EMB = FakeEmbedder()


def q(text: str) -> np.ndarray:
    return EMB.embed_texts([text])[0]


@pytest.fixture
def index(tmp_path) -> SceneIndex:
    return build_index(tmp_path)


def _stores(index):
    stores = [NumpyStore(index)]
    dsn = os.environ.get("KAGAMI_TEST_PG_DSN")
    if dsn:
        pg = PgVectorStore(dsn)
        pg.load(index)
        stores.append(pg)
    return stores


def test_collapse_per_anime_limits_each_show():
    rows = [(0.9, {"anime_id": 1}), (0.8, {"anime_id": 1}), (0.7, {"anime_id": 1}), (0.6, {"anime_id": 2})]
    assert [r["anime_id"] for _, r in collapse_per_anime(rows, k=3, per_anime=1)] == [1, 2]
    assert len(collapse_per_anime(rows, k=3, per_anime=0)) == 3


def test_index_round_trip(index, tmp_path):
    index.save(tmp_path / "idx")
    loaded = SceneIndex.load(tmp_path / "idx")
    assert loaded.scenes.equals(index.scenes)
    np.testing.assert_allclose(loaded.embeddings, index.embeddings)


def test_text_query_ranks_matching_show_first(index):
    for store in _stores(index):
        hits = store.search(q("a red scene"), k=5, filters=SearchFilters(), per_anime=0)
        assert hits[0].anime["title"] == "Crimson Blade", store.name
        assert hits[0].score >= hits[-1].score
        assert {h.anime["anime_id"] for h in hits[:3]} == {1}


def test_per_anime_collapse_and_filters(index):
    for store in _stores(index):
        hits = store.search(q("blue"), k=3, filters=SearchFilters(), per_anime=1)
        assert [h.anime["anime_id"] for h in hits] == [3, 2, 1] or len({h.anime["anime_id"] for h in hits}) == 3
        fantasy = store.search(q("red"), k=10, filters=SearchFilters(genres=["Fantasy"]), per_anime=0)
        assert {h.anime["anime_id"] for h in fantasy} == {2, 3}, store.name
        recent = store.search(q("red"), k=10, filters=SearchFilters(year_min=2012, formats=["TV"]), per_anime=0)
        assert {h.anime["anime_id"] for h in recent} == {3}, store.name
        covers = store.search(q("red"), k=10, filters=SearchFilters(kinds=["cover"]), per_anime=0)
        assert len(covers) == 3 and {h.kind for h in covers} == {"cover"}, store.name
        none = store.search(q("red"), k=10, filters=SearchFilters(year_min=2099), per_anime=0)
        assert none == [], store.name


def test_anime_lookup(index):
    for store in _stores(index):
        assert store.anime(2)["title"] == "Forest Song"
        assert store.anime(999) is None
        assert len(store.scenes_for_anime(2)) == 3
        assert store.count() == 9
        assert store.manifest()["model"] == "fake"


def test_mismatched_index_rejected(index):
    index.embeddings = index.embeddings[:-1]
    with pytest.raises(ValueError):
        NumpyStore(index)


def test_per_anime_cap_still_returns_k_when_one_show_dominates(tmp_path):
    index = build_index(tmp_path, scenes_per_anime=30)  # 30 red shots outrank everything for "red"
    for store in _stores(index):
        hits = store.search(q("red"), k=3, filters=SearchFilters(), per_anime=1)
        assert len(hits) == 3, store.name
        assert len({h.anime["anime_id"] for h in hits}) == 3, store.name


def test_facets(index):
    for store in _stores(index):
        f = store.facets()
        assert f["genres"][0] == {"value": "Fantasy", "count": 2}, store.name
        assert {g["value"] for g in f["genres"]} == {"Action", "Fantasy", "Slice of Life"}
        assert f["formats"] == ["MOVIE", "TV"] and f["kinds"] == ["cover", "video"]
        assert (f["year_min"], f["year_max"]) == (2010, 2020)


def test_embedding_lookup(index):
    sid = index.scenes["scene_id"].iloc[0]
    for store in _stores(index):
        np.testing.assert_allclose(store.embedding(sid), index.embeddings[0], atol=1e-5)
        assert store.embedding("missing") is None


def test_exclude_scene_ids(index):
    sid = index.scenes["scene_id"].iloc[0]
    for store in _stores(index):
        hits = store.search(index.embeddings[0], k=20, filters=SearchFilters(exclude_scene_ids=[sid]), per_anime=0)
        assert sid not in {h.scene_id for h in hits} and len(hits) == len(index.scenes) - 1, store.name
