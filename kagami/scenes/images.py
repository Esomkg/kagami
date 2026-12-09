"""Download images for embedding, with an on-disk cache keyed by URL."""

from __future__ import annotations

import hashlib
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

log = logging.getLogger(__name__)

# YouTube serves a 120x90 grey placeholder instead of a 404 for some missing frames.
MIN_SIDE_PX = 100


def cache_path(cache_dir: Path, url: str) -> Path:
    return cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".jpg")


def fetch_image(client: httpx.Client, url: str, cache_dir: Path) -> Image.Image | None:
    path = cache_path(cache_dir, url)
    try:
        if not path.exists():
            resp = client.get(url)
            if resp.status_code != 200:
                log.debug("skip %s: HTTP %s", url, resp.status_code)
                return None
            path.write_bytes(resp.content)
        img = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
    except (httpx.HTTPError, OSError) as e:
        log.debug("skip %s: %s", url, e)
        return None
    if min(img.size) < MIN_SIDE_PX:
        return None
    return img


def fetch_images(urls: list[str], cache_dir: Path, workers: int = 8) -> list[Image.Image | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=20, follow_redirects=True, headers={"User-Agent": "kagami/0.1"}) as client:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda u: fetch_image(client, u, cache_dir), urls))
