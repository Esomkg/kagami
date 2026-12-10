import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from kagami.api import create_app
from kagami.embeddings import FakeEmbedder
from kagami.store import NumpyStore
from tests.scene_fixtures import build_index


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(store=NumpyStore(build_index(tmp_path)), embedder=FakeEmbedder()))


def _png(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "store": "numpy",
        "model": "fake",
        "scenes": 9,
        "events": "off",
        "llm": "off",
    }


def test_text_search(client):
    body = client.get("/search", params={"q": "green forest", "k": 4}).json()
    assert body["mode"] == "text" and body["count"] == len(body["results"]) <= 4
    top = body["results"][0]
    assert top["anime"]["title"] == "Forest Song"
    # default per_anime=2 keeps at most two scenes of the same show
    ids = [r["anime"]["anime_id"] for r in body["results"]]
    assert max(ids.count(i) for i in set(ids)) <= 2
    # local keyframes are exposed under /thumbnails
    assert top["image_url"].startswith("/thumbnails/")


def test_text_search_filters(client):
    body = client.get("/search", params={"q": "red", "genre": ["Fantasy"], "per_anime": 0}).json()
    assert {r["anime"]["anime_id"] for r in body["results"]} == {2, 3}
    body = client.get("/search", params={"q": "red", "year_max": 2012, "format": "TV"}).json()
    assert {r["anime"]["anime_id"] for r in body["results"]} == {1}


def test_search_validation(client):
    assert client.get("/search").status_code == 422
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 422
    assert client.get("/search", params={"q": "x" * 301}).status_code == 422


def test_image_search(client):
    resp = client.post("/search/image", files={"file": ("shot.png", _png((10, 10, 230)), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "image" and body["query"] is None
    assert body["results"][0]["anime"]["title"] == "Ocean Drift"


def test_image_search_rejects_non_images_and_large_files(client, monkeypatch):
    resp = client.post("/search/image", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert resp.status_code == 400
    from kagami import api

    monkeypatch.setattr(api.settings, "max_upload_mb", 0)
    assert client.post("/search/image", files={"file": ("a.png", _png((1, 2, 3)), "image/png")}).status_code == 413


def test_anime_detail(client):
    body = client.get("/anime/1").json()
    assert body["anime"]["title"] == "Crimson Blade" and len(body["scenes"]) == 3
    assert client.get("/anime/404").status_code == 404


def test_default_embedder_follows_index_manifest(tmp_path, monkeypatch):
    from kagami import api

    store = NumpyStore(build_index(tmp_path))
    monkeypatch.setattr(api.settings, "embed_model", "google/siglip-something-else")
    monkeypatch.setattr(api, "default_store", lambda: store)
    api.default_embedder.cache_clear()
    try:
        assert api.default_embedder().name == "fake"
    finally:
        api.default_embedder.cache_clear()


def test_local_thumbnail_urls_are_escaped():
    from kagami.api import _local_url

    assert _local_url("data/thumbnails/ep #1-abc_0001.jpg") == "/thumbnails/ep%20%231-abc_0001.jpg"
    assert _local_url("https://img.example/a.jpg") == "https://img.example/a.jpg"


def test_image_search_rejects_oversized_dimensions(client, monkeypatch):
    from kagami import api

    monkeypatch.setattr(api.settings, "max_upload_pixels", 64 * 63)
    assert client.post("/search/image", files={"file": ("a.png", _png((1, 2, 3)), "image/png")}).status_code == 413


def test_upload_rejected_from_content_length_before_parsing(client, monkeypatch):
    from kagami import api

    monkeypatch.setattr(api.settings, "max_upload_mb", 1)
    big = b"x" * (2 * 1024 * 1024)
    origin = {"Origin": "http://localhost:3000"}
    resp = client.post("/search/image", files={"file": ("a.png", big, "image/png")}, headers=origin)
    assert resp.status_code == 413
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"  # browser can read the error


def test_chunked_upload_without_length_is_capped(client, monkeypatch):
    from kagami import api

    monkeypatch.setattr(api.settings, "max_upload_mb", 1)
    boundary = "kagamiboundary"
    head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'.encode()

    def body():  # a generator body is sent chunked, with no Content-Length
        yield head
        for _ in range(64):
            yield b"x" * 65536
        yield f"\r\n--{boundary}--\r\n".encode()

    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Origin": "http://localhost:3000"}
    resp = client.post("/search/image", content=body(), headers=headers)
    assert resp.status_code == 413
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_facets_endpoint(client):
    body = client.get("/facets").json()
    assert body["year_min"] == 2010 and "Fantasy" in {g["value"] for g in body["genres"]}


def test_similar_scenes(client):
    seed = client.get("/search", params={"q": "red", "k": 1}).json()["results"][0]
    body = client.get(f"/search/similar/{seed['scene_id']}", params={"k": 3}).json()
    assert body["mode"] == "similar" and body["count"] == 3
    assert seed["scene_id"] not in {r["scene_id"] for r in body["results"]}
    assert body["results"][0]["anime"]["anime_id"] == seed["anime"]["anime_id"]
    assert client.get("/search/similar/nope").status_code == 404
    # the seed doesn't count against its show's per_anime cap
    capped = client.get(f"/search/similar/{seed['scene_id']}", params={"k": 5, "per_anime": 1}).json()
    assert [r["anime"]["anime_id"] for r in capped["results"]].count(seed["anime"]["anime_id"]) == 1
