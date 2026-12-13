import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kagami.api import create_app
from kagami.embeddings import FakeEmbedder
from kagami.explain import Explainer
from kagami.llm import FakeLLM, LLMGuard, WindowLimiter, parse_json
from kagami.rewrite import fused_vector, rewrite
from kagami.store import NumpyStore
from tests.scene_fixtures import build_index

LIKED = {"anime_id": 1, "title": "Steins;Gate", "genres": ["Sci-Fi", "Thriller"], "tags": ["Time Travel"]}
TARGET = {"anime_id": 2, "title": "Erased", "genres": ["Mystery", "Thriller"], "tags": ["Time Travel"], "synopsis": "x"}
OTHER = {"anime_id": 3, "title": "Death Note", "genres": ["Thriller"], "tags": []}
CATALOGUE = [LIKED, TARGET, OTHER]


def guard(reply, **kw) -> LLMGuard:
    return LLMGuard(FakeLLM(reply), **{"daily_token_budget": 0, "requests_per_ip_hour": 0, **kw})


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('```json\n["a", "b"]\n```') == ["a", "b"]
    assert parse_json('Sure! {"because": "X", "reason": "Y"} hope that helps') == {"because": "X", "reason": "Y"}
    assert parse_json("no json here") is None


def test_guard_caches_and_falls_back_on_failure():
    g = guard(lambda s, u: "hi")
    assert g.call("k", "s", "u", 10) == "hi"
    assert g.call("k", "s", "u", 10) == "hi"
    assert g.llm.calls == 1 and g.stats()["cache_hits"] == 1

    def boom(s, u):
        raise TimeoutError("slow")

    failing = guard(boom)
    assert failing.call("k", "s", "u", 10) is None
    assert failing.stats()["failures"] == 1
    assert LLMGuard(None).call("k", "s", "u", 10) is None


def test_guard_stops_at_daily_token_budget_and_per_ip_limit():
    g = guard(lambda s, u: "x" * 400, daily_token_budget=150)
    assert g.call("a", "s", "u", 10) is not None  # ~100 output tokens + a few input
    assert g.call("b", "s", "u", 10) is not None
    assert g.call("c", "s", "u", 10) is None
    assert g.stats()["over_budget"] == 1
    limited = guard(lambda s, u: "x", requests_per_ip_hour=2)
    assert [limited.call(k, "s", "u", 10, client_ip="1.2.3.4") for k in "abc"] == ["x", "x", None]
    assert limited.call("d", "s", "u", 10, client_ip="5.6.7.8") == "x"
    assert limited.call("a", "s", "u", 10, client_ip="1.2.3.4") == "x"  # cached answers are free


def test_window_limiter_slides():
    lim = WindowLimiter(2, window_s=10)
    assert [lim.allow("ip", now=t) for t in (0, 1, 2, 11)] == [True, True, False, True]


def test_rewrite_parses_dedupes_and_caps():
    g = guard(lambda s, u: json.dumps(["a ghost girl", "A ghost girl", "", 5, "a haunted school at night", "x", "y"]))
    assert rewrite(g, "sad  ghost anime", n=3) == ["a ghost girl", "a haunted school at night", "x"]
    assert rewrite(guard(lambda s, u: "not json"), "q") == []
    assert rewrite(LLMGuard(None), "q") == []


def test_fused_vector_keeps_the_original_query_dominant():
    e = FakeEmbedder()
    plain = fused_vector(e, "a red scene", [])
    np.testing.assert_allclose(plain, e.embed_texts(["a red scene"])[0])
    fused = fused_vector(e, "a red scene", ["a blue scene", "a blue sky"])
    assert abs(np.linalg.norm(fused) - 1) < 1e-5
    red, blue = e.embed_texts(["red", "blue"])
    assert fused @ red > 0.3 and fused @ blue > 0.3


def test_explanation_must_be_grounded():
    good = '{"because": "Steins;Gate", "reason": "Like Steins;Gate, Erased is a time-travel thriller."}'
    out = Explainer(guard(lambda s, u: good), CATALOGUE).explain(2, [1])
    assert (out.source, out.because) == ("llm", "Steins;Gate")
    for bad in (
        '{"because": "Naruto", "reason": "Like Naruto, it is great."}',  # not a liked show
        '{"because": "Steins;Gate", "reason": "Like Steins;Gate and Death Note, a thriller."}',  # other show
        '{"because": "Steins;Gate", "reason": "' + "word " * 40 + '"}',  # too long
        "I think you'd like it",
    ):
        out = Explainer(guard(lambda s, u, bad=bad: bad), CATALOGUE).explain(2, [1])
        assert out.source == "template"
        assert out.reason == "It shares Thriller, Time Travel with Steins;Gate, which you liked."


def test_sequel_titles_are_not_mistaken_for_other_shows():
    season2 = {"anime_id": 4, "title": "Steins;Gate Season 2", "genres": ["Sci-Fi"], "tags": []}
    reply = '{"because": "Steins;Gate", "reason": "Steins;Gate Season 2 continues the story of Steins;Gate."}'
    out = Explainer(guard(lambda s, u: reply), [*CATALOGUE, season2]).explain(4, [1])
    assert out.source == "llm"
    sneaky = '{"because": "Steins;Gate Season 2", "reason": "Like Steins;Gate Season 2 and Erased."}'
    assert Explainer(guard(lambda s, u: sneaky), [*CATALOGUE, season2]).explain(3, [4]).rejected == "ungrounded"


def test_unliked_sequel_of_a_liked_show_is_rejected():
    season2 = {"anime_id": 4, "title": "Steins;Gate Season 2", "genres": ["Sci-Fi"], "tags": []}
    reply = '{"because": "Steins;Gate", "reason": "Like Steins;Gate and Steins;Gate Season 2."}'
    assert Explainer(guard(lambda s, u: reply), [*CATALOGUE, season2]).explain(3, [1]).rejected == "ungrounded"


def test_malformed_because_falls_back_instead_of_raising():
    reply = '{"because": ["Steins;Gate"], "reason": "Time travel."}'
    assert Explainer(guard(lambda s, u: reply), CATALOGUE).explain(3, [1]).rejected == "ungrounded"


def test_explanation_without_llm_or_likes_uses_templates():
    ex = Explainer(LLMGuard(None), CATALOGUE)
    assert ex.explain(2, [1]).source == "template"
    assert ex.explain(2, []).reason.startswith("Popular on Kagami")
    assert ex.explain(99, [1]) is None


@pytest.fixture
def client(tmp_path):
    def reply(system, user):
        if "JSON array" in system:
            return '["a crimson sunset", "red flowers"]'
        title = user.split("LIKED:\n")[1].split(" |")[0]
        return json.dumps({"because": title, "reason": f"Fans of {title} will enjoy this one."})

    app = create_app(store=NumpyStore(build_index(tmp_path)), embedder=FakeEmbedder(), llm=FakeLLM(reply))
    return TestClient(app)


def test_search_rewrite_and_explain_endpoints(client):
    plain = client.get("/search", params={"q": "a red scene"}).json()
    assert plain["rewrites"] == []
    rewritten = client.get("/search", params={"q": "a red scene", "rewrite": "true"}).json()
    assert rewritten["rewrites"] == ["a crimson sunset"] and rewritten["count"] > 0
    r = client.post("/recommend/explain", json={"anime_id": 2, "liked": [1]})
    assert r.json() == {
        "anime_id": 2,
        "reason": "Fans of Crimson Blade will enjoy this one.",
        "because": "Crimson Blade",
        "source": "llm",
    }
    assert client.post("/recommend/explain", json={"anime_id": 999999, "liked": []}).status_code == 404
    usage = client.get("/llm/usage").json()
    assert usage["calls"] == 2 and usage["provider"] == "fake"
