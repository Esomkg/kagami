"""Split a local video into scenes and keep one keyframe per scene.

For videos you own or have a licence for. Only small keyframe thumbnails are written, never the video itself.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import pandas as pd
from scenedetect import ContentDetector, detect

from kagami.scenes.sources import SCENE_COLUMNS

THUMB_WIDTH = 480


def detect_scenes(video_path: Path, threshold: float = 27.0, min_scene_len_s: float = 1.0) -> list[tuple[float, float]]:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    scenes = detect(
        str(video_path), ContentDetector(threshold=threshold, min_scene_len=max(1, int(fps * min_scene_len_s)))
    )
    if not scenes:
        return [(0.0, frames / fps)]
    return [(start.seconds, end.seconds) for start, end in scenes]


def extract_keyframes(video_path: Path, thumb_dir: Path, anime_id: int, **detect_kwargs) -> pd.DataFrame:
    """Return scene rows for ``video_path`` and write one JPEG thumbnail per scene (middle frame)."""
    thumb_dir.mkdir(parents=True, exist_ok=True)
    # Stem plus a hash of the full path, so ep01.mp4 and ep01.mkv (or same names in other folders) stay distinct.
    key = f"{video_path.stem}-{hashlib.sha1(str(video_path.resolve()).encode()).hexdigest()[:8]}"
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    try:
        for i, (start, end) in enumerate(detect_scenes(video_path, **detect_kwargs)):
            cap.set(cv2.CAP_PROP_POS_MSEC, (start + end) / 2 * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (THUMB_WIDTH, int(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)
            thumb = thumb_dir / f"{key}_{i:04d}.jpg"
            cv2.imwrite(str(thumb), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            rows.append(
                {
                    "scene_id": f"{anime_id}:video:{key}:{i:04d}",
                    "anime_id": int(anime_id),
                    "kind": "video",
                    "image_url": thumb.as_posix(),
                    "video_url": video_path.as_posix(),
                    "position": None,
                    "start_s": round(start, 3),
                    "end_s": round(end, 3),
                }
            )
    finally:
        cap.release()
    return pd.DataFrame(rows, columns=SCENE_COLUMNS)
