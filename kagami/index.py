"""Build and load the scene index.

python -m kagami.index build                 # AniList covers, banners and trailer frames -> data/index/
python -m kagami.index build --videos DIR --video-anime-id 16498   # also index local videos you own
python -m kagami.index load-pg               # copy data/index/ into Postgres + pgvector
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from kagami.config import settings
from kagami.embeddings import Embedder, get_embedder
from kagami.scenes.images import fetch_images
from kagami.scenes.sources import scenes_from_anime
from kagami.store import PgVectorStore, SceneIndex

log = logging.getLogger("kagami.index")

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _load_local(url: str) -> Image.Image | None:
    try:
        return Image.open(url).convert("RGB")
    except OSError:
        return None


def embed_scenes(
    scenes: pd.DataFrame, embedder: Embedder, cache_dir: Path, chunk: int = 256
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fetch and embed every scene image; drop scenes whose image is missing or unusable."""
    keep, vectors = [], []
    for start in range(0, len(scenes), chunk):
        part = scenes.iloc[start : start + chunk]
        remote = part["image_url"].str.startswith("http")
        images: list[Image.Image | None] = [None] * len(part)
        fetched = iter(fetch_images(part.loc[remote, "image_url"].tolist(), cache_dir))
        for i, (is_remote, url) in enumerate(zip(remote, part["image_url"], strict=True)):
            images[i] = next(fetched) if is_remote else _load_local(url)
        ok = [i for i, img in enumerate(images) if img is not None]
        if ok:
            vectors.append(embedder.embed_images([images[i] for i in ok]))
            keep.extend(part.index[ok])
        log.info("embedded %d/%d scenes (%d usable)", min(start + chunk, len(scenes)), len(scenes), len(keep))
    emb = np.concatenate(vectors) if vectors else np.zeros((0, embedder.dim), np.float32)
    return scenes.loc[keep].reset_index(drop=True), emb


def build(
    anime_path: Path,
    embedder: Embedder,
    kinds: tuple[str, ...] = ("cover", "banner", "trailer"),
    limit_anime: int | None = None,
    videos: Path | None = None,
    video_anime_id: int | None = None,
    cache_dir: Path | None = None,
) -> SceneIndex:
    t0 = time.time()
    anime = pd.read_parquet(anime_path)
    if limit_anime:
        anime = anime.head(limit_anime)
    scenes = scenes_from_anime(anime, kinds)
    if videos:
        from kagami.scenes.video import extract_keyframes

        if video_anime_id is None or video_anime_id not in set(anime["anime_id"]):
            raise SystemExit("--video-anime-id must be an anime_id present in anime.parquet")
        for path in sorted(p for p in videos.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS):
            scenes = pd.concat([scenes, extract_keyframes(path, settings.thumb_dir, video_anime_id)], ignore_index=True)
    candidates = len(scenes)
    scenes, emb = embed_scenes(scenes, embedder, cache_dir or settings.image_cache_dir)
    manifest = {
        "model": embedder.name,
        "dim": int(emb.shape[1]),
        "n_scenes": len(scenes),
        "n_skipped": candidates - len(scenes),
        "n_anime": int(scenes["anime_id"].nunique()),
        "kinds": list(kinds) + (["video"] if videos else []),
        "anime_parquet_md5": _md5(anime_path),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build_seconds": round(time.time() - t0, 1),
    }
    return SceneIndex(scenes=scenes, embeddings=emb, anime=anime, manifest=manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--kinds", default="cover,banner,trailer")
    b.add_argument("--limit-anime", type=int, default=None)
    b.add_argument("--videos", type=Path, default=None)
    b.add_argument("--video-anime-id", type=int, default=None)
    b.add_argument("--model", default=settings.embed_model)
    sub.add_parser("load-pg")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.cmd == "build":
        index = build(
            settings.processed_dir / "anime.parquet",
            get_embedder(args.model, settings.embed_batch_size),
            kinds=tuple(args.kinds.split(",")),
            limit_anime=args.limit_anime,
            videos=args.videos,
            video_anime_id=args.video_anime_id,
        )
        index.save(settings.index_dir)
        log.info("index written to %s: %s", settings.index_dir, index.manifest)
    else:
        index = SceneIndex.load(settings.index_dir)
        PgVectorStore(settings.pg_dsn).load(index)
        log.info("loaded %d scenes into Postgres", len(index.scenes))


if __name__ == "__main__":
    main()
