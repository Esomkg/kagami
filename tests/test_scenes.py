from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from kagami import index as index_mod
from kagami.embeddings import FakeEmbedder
from kagami.scenes.images import MIN_SIDE_PX, fetch_images
from kagami.scenes.sources import scenes_from_anime
from kagami.scenes.video import extract_keyframes


def _anime(**overrides) -> pd.DataFrame:
    row = {
        "anime_id": 7,
        "cover_url": "https://s4.anilist.co/cover.jpg",
        "banner_url": "https://s4.anilist.co/banner.jpg",
        "trailer_site": "youtube",
        "trailer_id": "abc123DEF45",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_scene_sources_cover_banner_and_trailer_frames():
    scenes = scenes_from_anime(_anime())
    assert scenes["kind"].tolist() == ["cover", "banner", "trailer", "trailer", "trailer"]
    assert scenes["scene_id"].is_unique
    trailer = scenes[scenes["kind"] == "trailer"]
    assert trailer["image_url"].tolist() == [f"https://i.ytimg.com/vi/abc123DEF45/hq{i}.jpg" for i in (1, 2, 3)]
    assert trailer["position"].tolist() == [0.25, 0.5, 0.75]
    assert set(trailer["video_url"]) == {"https://www.youtube.com/watch?v=abc123DEF45"}


def test_scene_sources_skip_missing_and_non_youtube():
    scenes = scenes_from_anime(_anime(banner_url=None, trailer_site="dailymotion"))
    assert scenes["kind"].tolist() == ["cover"]
    assert scenes_from_anime(_anime(), kinds=("trailer",))["kind"].unique().tolist() == ["trailer"]


def test_fetch_images_caches_and_rejects_placeholders(tmp_path, respx_mock):
    import io

    def png(size):
        buf = io.BytesIO()
        Image.new("RGB", size, (200, 0, 0)).save(buf, format="PNG")
        return buf.getvalue()

    good = respx_mock.get("https://img.example/good.png").respond(200, content=png((320, 180)))
    respx_mock.get("https://img.example/tiny.png").respond(200, content=png((120, 90)))
    respx_mock.get("https://img.example/missing.png").respond(404)
    urls = ["https://img.example/good.png", "https://img.example/tiny.png", "https://img.example/missing.png"]
    imgs = fetch_images(urls, tmp_path)
    assert imgs[0] is not None and imgs[0].size == (320, 180)
    assert imgs[1] is None and 90 < MIN_SIDE_PX
    assert imgs[2] is None
    fetch_images(urls[:1], tmp_path)
    assert good.call_count == 1  # second call served from the on-disk cache


def _write_video(path: Path, colors: list[tuple[int, int, int]], seconds_each: float = 2.0, fps: int = 12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    rng = np.random.default_rng(0)
    for color in colors:
        for _ in range(int(seconds_each * fps)):
            frame = np.full((120, 160, 3), color, np.uint8)
            frame = np.clip(frame.astype(int) + rng.integers(-3, 4, frame.shape), 0, 255).astype(np.uint8)
            writer.write(frame)
    writer.release()


def test_video_scene_detection_keeps_one_keyframe_per_cut(tmp_path):
    video = tmp_path / "ep01.mp4"
    _write_video(video, [(10, 10, 10), (240, 240, 240), (0, 0, 220)])  # BGR: black, white, red
    scenes = extract_keyframes(video, tmp_path / "thumbs", anime_id=5)
    assert len(scenes) == 3
    assert scenes["start_s"].tolist() == sorted(scenes["start_s"])
    assert scenes["start_s"].iloc[1] == np.float64(2.0)
    for url in scenes["image_url"]:
        assert Path(url).exists()
        assert Image.open(url).width == 480
    other = tmp_path / "other"
    other.mkdir()
    _write_video(other / "ep01.mp4", [(10, 10, 10), (240, 240, 240)])
    again = extract_keyframes(other / "ep01.mp4", tmp_path / "thumbs", anime_id=5)
    assert not set(again["scene_id"]) & set(scenes["scene_id"])
    assert not set(again["image_url"]) & set(scenes["image_url"])
    last = np.asarray(Image.open(scenes["image_url"].iloc[2]).convert("RGB")).mean((0, 1))
    assert last[0] > 150 and last[2] < 60  # keyframe colour channels are converted correctly


def test_build_skips_unusable_images_and_writes_manifest(tmp_path, monkeypatch):
    anime = pd.DataFrame(
        [
            {
                "anime_id": aid,
                "title": f"Show {aid}",
                "cover_url": f"https://img.example/{aid}.jpg",
                "banner_url": None,
                "trailer_site": None,
                "trailer_id": None,
            }
            for aid in (1, 2, 3)
        ]
    )
    path = tmp_path / "anime.parquet"
    anime.to_parquet(path)

    def fake_fetch(urls, cache_dir, workers=8):
        return [None if u.endswith("/2.jpg") else Image.new("RGB", (200, 200), (255, 0, 0)) for u in urls]

    monkeypatch.setattr(index_mod, "fetch_images", fake_fetch)
    built = index_mod.build(path, FakeEmbedder(), cache_dir=tmp_path / "cache")
    assert built.scenes["anime_id"].tolist() == [1, 3]
    assert built.embeddings.shape == (2, FakeEmbedder.dim)
    assert built.manifest["n_skipped"] == 1 and built.manifest["n_scenes"] == 2
    built.save(tmp_path / "index")
    assert (tmp_path / "index" / "manifest.json").exists()
