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
    monkeypatch.setattr(evaluate, "index_lock_md5", lambda: "lock-md5")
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
    assert metrics["provenance"]["model"] == "fake" and metrics["provenance"]["index_lock_md5"] == "lock-md5"


def test_check_passes_and_reports(setup):
    metrics, queries = setup
    assert evaluate.check(metrics, THRESHOLDS, metrics, queries) == []
    assert "Gate: passed" in evaluate.report(metrics, metrics, [])


def test_check_fails_on_threshold_regression_and_staleness(setup, monkeypatch):
    metrics, queries = setup
    worse = copy.deepcopy(metrics)
    worse["image"]["summary"]["hit_at_1"] = 0.4
    failures = evaluate.check(worse, THRESHOLDS, metrics, queries)
    assert any("below the threshold" in f for f in failures)
    assert any("regressed" in f for f in failures)

    queries.write_text(queries.read_text() + "# edited\n")
    monkeypatch.setattr(evaluate, "index_lock_md5", lambda: "another-index")
    failures = evaluate.check(metrics, THRESHOLDS, None, queries)
    assert len(failures) == 2 and all("dvc repro evaluate" in f for f in failures)


def test_committed_metrics_pass_the_gate():
    """The same check CI runs: committed metrics match dvc.lock and evals/search_queries.yaml."""
    import json

    metrics = json.loads(evaluate.METRICS.read_text())
    baseline = json.loads(evaluate.BASELINE.read_text())
    thresholds = yaml.safe_load(evaluate.THRESHOLDS.read_text())
    assert evaluate.check(metrics, thresholds, baseline) == []
