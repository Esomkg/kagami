import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from kagami import experiments
from kagami.api import EventsRateLimiter, _client_ip, create_app
from kagami.config import settings
from kagami.embeddings import FakeEmbedder
from kagami.events import FirehoseSink, LocalSink, S3Sink, export, record, to_frame
from kagami.online import Activity, OnlineFeatures, build_frame
from kagami.store import NumpyStore
from tests.scene_fixtures import build_index

VISITOR = "visitor-0001"


@pytest.fixture
def sink(tmp_path):
    return LocalSink(tmp_path / "events")


@pytest.fixture
def client(tmp_path, sink):
    return TestClient(create_app(NumpyStore(build_index(tmp_path)), FakeEmbedder(), sink=sink))


def test_events_are_stored_with_the_visitor_arm(client, sink):
    batch = {
        "visitor_id": VISITOR,
        "events": [
            {"type": "search", "surface": "search", "query": "rainy rooftop", "mode": "text", "results": 24},
            {"type": "click", "surface": "for_you", "anime_id": 2, "position": 0, "request_id": "abc"},
        ],
    }
    assert client.post("/events", json=batch).json() == {"accepted": 2}
    df = export(sink.directory.parent / "events.parquet", str(sink.directory))
    assert list(df["type"]) == ["search", "click"]
    assert set(df["variant"]) == {experiments.assign(VISITOR, "recs-hybrid-vs-als", 0.5)}
    assert df.loc[1, "anime_id"] == 2 and df.loc[0, "query"] == "rainy rooftop"


@pytest.mark.parametrize(
    "batch",
    [
        {"visitor_id": "x", "events": [{"type": "search"}]},  # id too short
        {"visitor_id": VISITOR, "events": []},
        {"visitor_id": VISITOR, "events": [{"type": "search"}] * 51},
        {"visitor_id": VISITOR, "events": [{"type": "purchase"}]},
        {"visitor_id": VISITOR, "events": [{"type": "click", "anime_id": -1}]},
        {"visitor_id": VISITOR, "events": [{"type": "click", "anime_id": 2**63}]},  # would break the Int64 export
    ],
)
def test_invalid_event_batches_are_rejected(client, batch):
    assert client.post("/events", json=batch).status_code == 422


def test_events_rate_limiter_caps_requests_and_distinct_visitors(tmp_path, sink):
    lim = EventsRateLimiter(max_requests=3, window_s=60.0, max_visitors=2, visitor_window_s=3600.0)
    assert lim.allow("1.2.3.4", "visitor-0001", now=0.0)
    assert lim.allow("1.2.3.4", "visitor-0002", now=1.0)
    # Third distinct visitor from the same IP is blocked, without consuming a request slot
    assert not lim.allow("1.2.3.4", "visitor-0003", now=2.0)
    # Existing visitor still works up to max_requests, then hits the request cap
    assert lim.allow("1.2.3.4", "visitor-0001", now=3.0)
    assert not lim.allow("1.2.3.4", "visitor-0001", now=4.0)
    # Another IP is unaffected, and expiry opens the windows again
    assert lim.allow("5.6.7.8", "visitor-0003", now=4.0)
    assert lim.allow("1.2.3.4", "visitor-0001", now=65.0)
    assert lim.allow("1.2.3.4", "visitor-0003", now=3700.0)

    c = TestClient(
        create_app(
            NumpyStore(build_index(tmp_path)),
            FakeEmbedder(),
            sink=sink,
            events_limiter=EventsRateLimiter(max_requests=10, max_visitors=1),
        )
    )
    ev = [{"type": "like", "anime_id": 1}]
    assert c.post("/events", json={"visitor_id": "visitor-0001", "events": ev}).status_code == 202
    assert c.post("/events", json={"visitor_id": "visitor-0002", "events": ev}).status_code == 429
    df = export(sink.directory.parent / "events.parquet", str(sink.directory))
    assert list(df["visitor_id"]) == ["visitor-0001"]

    # Disabling both limits (for isolated local simulation) lets many distinct visitors replay from one IP
    sim_sink = LocalSink(tmp_path / "sim_events")
    sim_client = TestClient(
        create_app(
            NumpyStore(build_index(tmp_path)),
            FakeEmbedder(),
            sink=sim_sink,
            events_limiter=EventsRateLimiter(max_requests=0, max_visitors=0),
        )
    )
    for i in range(25):
        assert sim_client.post("/events", json={"visitor_id": f"sim-{i:08d}", "events": ev}).status_code == 202
    sim_df = export(tmp_path / "sim.parquet", str(sim_sink.directory))
    assert sim_df["visitor_id"].nunique() == 25


def test_client_ip_respects_trusted_proxies(monkeypatch):
    class FakeReq:
        def __init__(self, xff: str, host: str = "10.0.0.1"):
            self.headers = {"x-forwarded-for": xff} if xff else {}
            self.client = type("C", (), {"host": host})()

    monkeypatch.setattr(settings, "trusted_proxies", 0)
    assert _client_ip(FakeReq("9.9.9.9, 203.0.113.5, 198.51.100.1")) == "10.0.0.1"
    monkeypatch.setattr(settings, "trusted_proxies", 2)
    # CloudFront appends viewer IP, ALB appends CloudFront IP -> parts[-2] cannot be spoofed by leading entries
    assert _client_ip(FakeReq("9.9.9.9, 203.0.113.5, 198.51.100.1")) == "203.0.113.5"
    assert _client_ip(FakeReq("203.0.113.5, 198.51.100.1")) == "203.0.113.5"


def test_assignment_is_sticky_and_balanced():
    ids = [f"visitor-{i:05d}" for i in range(4000)]
    arms = [experiments.assign(v, "exp", 0.5) for v in ids]
    assert arms == [experiments.assign(v, "exp", 0.5) for v in ids]
    assert 0.46 < arms.count("hybrid") / len(arms) < 0.54
    assert {experiments.assign(v, "exp", 0.0) for v in ids} == {"als"}
    # a different experiment reshuffles visitors
    assert arms != [experiments.assign(v, "other", 0.5) for v in ids]


def test_export_reads_local_and_gzipped_firehose_files(tmp_path):
    rows = [
        record(VISITOR, {"type": "like", "anime_id": 3}),
        record(VISITOR, {"type": "recommend", "anime_ids": [1, 2]}),
    ]
    (tmp_path / "dt=2026-12-01").mkdir()
    (tmp_path / "dt=2026-12-01" / "a.jsonl").write_text(json.dumps(rows[0]) + "\nnot json\n")
    with gzip.open(tmp_path / "dt=2026-12-01" / "b.gz", "wt") as f:
        f.write(json.dumps(rows[1]) + "\n")
    df = export(tmp_path / "out.parquet", str(tmp_path))
    assert sorted(df["type"]) == ["like", "recommend"]
    assert df.set_index("type").loc["recommend", "anime_ids"] == [1, 2]
    assert pd.read_parquet(tmp_path / "out.parquet").shape == df.shape


def test_empty_export_keeps_the_schema(tmp_path):
    df = export(tmp_path / "out.parquet", str(tmp_path / "missing"))
    assert df.empty and "variant" in df.columns and str(df["ts"].dtype) == "datetime64[ns, UTC]"


def test_firehose_sink_resends_only_failed_records():
    class Client:
        def __init__(self):
            self.calls = []

        def put_record_batch(self, DeliveryStreamName, Records):  # noqa: N803
            self.calls.append(len(Records))
            if len(self.calls) == 1:
                return {"FailedPutCount": 1, "RequestResponses": [{}, {"ErrorCode": "Throttled"}, {}]}
            return {"FailedPutCount": 0, "RequestResponses": [{}] * len(Records)}

    c = Client()
    FirehoseSink("stream", client=c).write([record(VISITOR, {"type": "search"}) for _ in range(3)])
    assert c.calls == [3, 1]


def test_s3_sink_writes_firehose_layout_that_export_reads():
    class Client:
        objects: dict[str, bytes] = {}

        def put_object(self, Bucket, Key, Body, **kw):
            self.objects[f"{Bucket}/{Key}"] = Body

    c = Client()
    sink = S3Sink("s3://bucket/events", client=c, max_records=3, start=False)
    sink.write([record(VISITOR, {"type": "search"}) for _ in range(2)])
    assert not c.objects  # buffered
    sink.write([record(VISITOR, {"type": "click", "anime_id": 5})])  # reaches max_records
    sink.flush()  # nothing left: no empty object
    [(key, body)] = c.objects.items()
    assert key.startswith("bucket/events/dt=") and key.endswith(".jsonl.gz")
    df = to_frame(gzip.decompress(body).decode().splitlines())
    assert df["type"].tolist() == ["search", "search", "click"]


def test_s3_sink_close_waits_for_in_flight_upload_and_flushes_remainder():
    import threading

    started, release = threading.Event(), threading.Event()
    uploaded: list[bytes] = []

    class SlowClient:
        def put_object(self, Bucket, Key, Body, **kw):
            if not started.is_set():
                started.set()
                release.wait(timeout=5)
            uploaded.append(Body)

    sink = S3Sink("s3://bucket/events", client=SlowClient(), flush_s=0.02, max_records=100, start=True)
    sink.write([record(VISITOR, {"type": "like", "anime_id": 1})])
    assert started.wait(timeout=2)
    # Buffer a second event while the first batch is still in flight
    sink.write([record(VISITOR, {"type": "like", "anime_id": 2})])
    closed = threading.Event()
    t = threading.Thread(target=lambda: (sink.close(timeout=5), closed.set()))
    t.start()
    # close() must not return while the periodic worker's upload is still blocked
    assert not closed.wait(timeout=0.1)
    release.set()
    t.join(timeout=2)
    assert closed.is_set()
    rows = [json.loads(line) for body in uploaded for line in gzip.decompress(body).decode().splitlines()]
    assert sorted(r["anime_id"] for r in rows) == [1, 2]


def _events(rows: list[dict]) -> pd.DataFrame:
    return to_frame(json.dumps(r) for r in rows)


def _simulated_test(n: int, ctr: dict[str, float], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        v = f"visitor-{i:05d}"
        arm = experiments.assign(v, "exp", 0.5)
        rid = f"r{i}"
        rows.append(
            record(
                v,
                {"type": "recommend", "surface": "for_you", "request_id": rid, "anime_ids": list(range(1, 11))},
                "exp",
                arm,
            )
        )
        for pos in range(10):
            if rng.random() < ctr[arm]:
                rows.append(record(v, {"type": "click", "surface": "for_you", "request_id": rid, "position": pos}))
    return _events(rows)


def test_ab_report_finds_a_real_difference():
    visitors = experiments.per_visitor(_simulated_test(1000, {"als": 0.05, "hybrid": 0.10}), "exp")
    result = experiments.analyse(visitors, 0.5)
    assert result["verdict"] == "hybrid wins on CTR"
    lo, hi = result["ctr_diff"]["ci95"]
    assert lo < 0.05 < hi and lo > 0
    assert result["srm_p_value"] > 0.001
    assert "Verdict: hybrid wins on CTR" in experiments.report(result, "exp")


def test_ab_report_without_a_difference_or_enough_data():
    same = experiments.analyse(
        experiments.per_visitor(_simulated_test(1000, {"als": 0.08, "hybrid": 0.08}), "exp"), 0.5
    )
    assert same["verdict"] == "no significant difference in CTR"
    small = experiments.analyse(experiments.per_visitor(_simulated_test(50, {"als": 0.05, "hybrid": 0.5}), "exp"), 0.5)
    assert small["verdict"].startswith("not enough data")


def test_redelivered_events_count_once():
    exposure = record("visitor-a", {"type": "recommend", "request_id": "r1", "anime_ids": [1, 2]}, "exp", "als")
    click = record("visitor-a", {"type": "click", "surface": "for_you", "request_id": "r1", "position": 0})
    v = experiments.per_visitor(_events([exposure, exposure, click, click]), "exp")
    assert v.loc["visitor-a", ["exposures", "impressions", "clicks"]].tolist() == [1, 2, 1]


def test_clicks_only_count_for_the_visitor_who_was_shown_the_row():
    rows = [
        record("visitor-a", {"type": "recommend", "request_id": "r1"}, "exp", "als"),
        record("visitor-b", {"type": "click", "surface": "for_you", "request_id": "r1"}),
        record("visitor-a", {"type": "click", "surface": "drawer", "request_id": "r1"}),
    ]
    v = experiments.per_visitor(_events(rows), "exp")
    assert v.loc["visitor-a", "clicks"] == 0 and "visitor-b" not in v.index


def test_activity_from_events():
    rows = [
        record(VISITOR, {"type": "click", "anime_id": 1}),
        record(VISITOR, {"type": "like", "anime_id": 2}),
        record(VISITOR, {"type": "click", "anime_id": 3}),
        record(VISITOR, {"type": "click", "anime_id": 1}),
        record(VISITOR, {"type": "unlike", "anime_id": 2}),
        record(VISITOR, {"type": "search"}),
    ]
    frame = build_frame(_events(rows))
    row = frame.iloc[0]
    assert row["recent_clicks"] == [1, 3] and row["recent_likes"] == [] and row["clicks"] == 3 and row["searches"] == 1


@pytest.fixture
def feast_repo(tmp_path):
    repo = tmp_path / "feature_repo"
    shutil.copytree(Path("feature_repo"), repo, ignore=shutil.ignore_patterns("__pycache__"))
    return repo


def test_feast_online_store_roundtrip(feast_repo):
    store = OnlineFeatures(feast_repo, "feature_store.yaml")
    assert not store.is_ready()
    store.apply()
    assert store.is_ready() and store.get(VISITOR) is None
    store.update(VISITOR, [{"type": "click", "anime_id": 5}, {"type": "like", "anime_id": 7}])
    assert store.update(VISITOR, [{"type": "click", "anime_id": 9}]) == Activity([9, 5], [7], 2, 0)
    assert store.get(VISITOR) == Activity([9, 5], [7], 2, 0)


def test_materialize_keeps_live_rows(feast_repo):
    from kagami.online import materialize

    store = OnlineFeatures(feast_repo, "feature_store.yaml")
    store.apply()
    store.update("visitor-live", [{"type": "click", "anime_id": 3}])
    events = _events(
        [
            record("visitor-live", {"type": "click", "anime_id": 1}),
            record("visitor-new1", {"type": "click", "anime_id": 2}),
        ]
    )
    assert materialize(store, events) == 1
    assert store.get("visitor-live").recent_clicks == [3]
    assert store.get("visitor-new1").recent_clicks == [2]


def test_recent_clicks_shape_recommendations(tmp_path, sink, feast_repo):
    from kagami.recsys.als import AlsModel
    from tests.test_recsys import PARAMS

    rows = [(u, a, 9) for u in range(1, 41) for a in ((1, 2) if u % 2 else (3,))] + [(u, 3, 6) for u in (1, 3)]
    model = AlsModel.train(pd.DataFrame(rows, columns=["user_id", "anime_id", "rating"]), PARAMS)
    store = OnlineFeatures(feast_repo, "feature_store.yaml")
    store.apply()
    c = TestClient(create_app(NumpyStore(build_index(tmp_path)), FakeEmbedder(), model, sink=sink, online=store))
    before = c.post("/recommend", json={"liked": [], "k": 3, "visitor_id": VISITOR}).json()
    assert before["from_clicks"] == 0 and before["model"] == "popularity"
    c.post("/events", json={"visitor_id": VISITOR, "events": [{"type": "click", "surface": "drawer", "anime_id": 1}]})
    after = c.post("/recommend", json={"liked": [], "k": 3, "visitor_id": VISITOR}).json()
    assert after["from_clicks"] == 1 and after["model"] == "als" and after["known"] == 1
    assert 1 not in [r["anime"]["anime_id"] for r in after["results"]]
    # each /recommend with a visitor id logs its exposure
    df = export(tmp_path / "e.parquet", str(sink.directory))
    exposures = df[df["type"] == "recommend"]
    assert list(exposures["request_id"]) == [before["request_id"], after["request_id"]]
    assert exposures["variant"].isna().all()  # no experiment without a hybrid model to compare against
