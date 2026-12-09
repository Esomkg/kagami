import copy

import numpy as np
import pytest
import yaml

from kagami import evaluate
from kagami.embeddings import FakeEmbedder
from tests.scene_fixtures import build_index

THRESHOLDS = {"minimum": {"text.ndcg_at_10": 0.5, "image.hit_at_1": 0.5}, "regression_tolerance": 0.03}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    index = build_index(tmp_path)
    index.scenes["kind"] = "trailer"
    index.save(tmp_path / "index")
    queries = tmp_path / "queries.yaml"
    queries.write_text(
        yaml.safe_dump(
            {
                "queries": [
                    {"id": "red", "q": "a red scene", "genres": ["Action"]},
                    {"id": "blue", "q": "something blue", "genres": ["Fantasy"]},
                ]
            }
        )
    )
    metrics = evaluate.run(tmp_path / "index", FakeEmbedder(), queries, image_n=3)
    return metrics, queries


def test_ndcg_at_k():
    assert evaluate.ndcg_at_k(np.array([1.0, 1.0, 0.0]), 2, 10) == 1.0
    assert evaluate.ndcg_at_k(np.array([0.0, 1.0]), 1, 10) == pytest.approx(1 / np.log2(3))
    assert evaluate.ndcg_at_k(np.array([0.0, 0.0]), 0, 10) == 0.0


def test_run_scores_text_and_image(setup):
    metrics, _ = setup
    red = metrics["text"]["per_query"]["red"]
    assert red["top"][0] == "Crimson Blade" and red["ndcg_at_10"] == 1.0
    assert metrics["text"]["per_query"]["blue"]["top"][0] == "Ocean Drift"
    assert set(metrics["text_templates"]) == set(evaluate.TEMPLATES)
    # every show has 3 near-identical frames, so leaving one out still finds the show first
    assert metrics["image"]["summary"]["hit_at_1"] == 1.0 and metrics["image"]["n_queries"] == 3
    assert metrics["provenance"]["model"] == "fake"


def test_check_passes_and_reports(setup):
    metrics, _ = setup
    assert evaluate.check(metrics, THRESHOLDS, metrics, []) == []
    assert "Gate: passed" in evaluate.report(metrics, metrics, [])


def test_check_fails_on_threshold_regression_and_provenance(setup):
    metrics, _ = setup
    worse = copy.deepcopy(metrics)
    worse["image"]["summary"]["hit_at_1"] = 0.4
    failures = evaluate.check(worse, THRESHOLDS, metrics, ["stale"])
    assert failures[0] == "stale"
    assert any("below the threshold" in f for f in failures)
    assert any("regressed" in f for f in failures)


def test_check_rejects_nan_and_other_template(setup):
    metrics, _ = setup
    empty = copy.deepcopy(metrics)
    empty["image"]["summary"]["hit_at_1"] = float("nan")  # no eligible image queries
    assert any("not a number" in f for f in evaluate.check(empty, THRESHOLDS, metrics, []))
    other = copy.deepcopy(metrics)
    other["text_template_string"] = "an anime screenshot of {q}"
    assert any("text template" in f for f in evaluate.check(other, THRESHOLDS, None, []))


def test_regression_of_exactly_the_tolerance_is_allowed(setup):
    metrics, _ = setup
    base, now = copy.deepcopy(metrics), copy.deepcopy(metrics)
    base["text"]["summary"]["ndcg_at_10"], now["text"]["summary"]["ndcg_at_10"] = 0.6775, 0.6475
    assert evaluate.check(now, THRESHOLDS, base, []) == []
    now["text"]["summary"]["ndcg_at_10"] = 0.6474
    assert any("regressed" in f for f in evaluate.check(now, THRESHOLDS, base, []))


def test_lock_failures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metrics = tmp_path / "metrics" / "search.json"
    metrics.parent.mkdir()
    metrics.write_text("{}")
    lock = tmp_path / "dvc.lock"

    def write_lock(metrics_md5, eval_index="idx.dir"):
        stages = {
            "index_scenes": {"outs": [{"path": "data/index", "md5": "idx.dir"}]},
            "evaluate": {
                "deps": [{"path": "data/index", "md5": eval_index}],
                "outs": [{"path": "metrics/search.json", "md5": metrics_md5}],
            },
        }
        lock.write_text(yaml.safe_dump({"stages": stages}))

    rel = evaluate.METRICS
    write_lock(evaluate._md5(metrics))
    assert evaluate.lock_failures(rel, lock) == []
    # a standalone `run` (or hand edit) rewrites the metrics without updating dvc.lock
    metrics.write_text('{"edited": true}')
    assert any("not the file" in f for f in evaluate.lock_failures(rel, lock))
    # index rebuilt after the eval ran
    write_lock(evaluate._md5(metrics), eval_index="old.dir")
    assert any("different data/index" in f for f in evaluate.lock_failures(rel, lock))
    lock.write_text("stages: {}")
    assert "no `evaluate` stage" in evaluate.lock_failures(rel, lock)[0]


def test_committed_metrics_pass_the_gate():
    """The same check CI runs: committed metrics are the DVC-recorded output for the locked index and queries."""
    import json

    metrics = json.loads(evaluate.METRICS.read_text())
    baseline = json.loads(evaluate.BASELINE.read_text())
    thresholds = yaml.safe_load(evaluate.THRESHOLDS.read_text())
    assert evaluate.check(metrics, thresholds, baseline, evaluate.lock_failures()) == []
