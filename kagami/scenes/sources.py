"""Build the scene catalogue: one row per image that can be embedded and searched.

Sources per anime (all referenced by URL, never redistributed):
- ``cover``   key visual from AniList
- ``banner``  wide banner art from AniList
- ``trailer`` YouTube's auto-generated frames of the official trailer, taken at about 25%, 50% and 75% of its length
"""

from __future__ import annotations

import pandas as pd

YOUTUBE_FRAMES = {"hq1": 0.25, "hq2": 0.50, "hq3": 0.75}

SCENE_COLUMNS = ["scene_id", "anime_id", "kind", "image_url", "video_url", "position", "start_s", "end_s"]


def youtube_frame_url(video_id: str, frame: str) -> str:
    return f"https://i.ytimg.com/vi/{video_id}/{frame}.jpg"


def scenes_from_anime(anime: pd.DataFrame, kinds: tuple[str, ...] = ("cover", "banner", "trailer")) -> pd.DataFrame:
    rows: list[dict] = []
    for a in anime.itertuples(index=False):
        if "cover" in kinds and a.cover_url:
            rows.append(_row(a.anime_id, "cover", a.cover_url))
        if "banner" in kinds and a.banner_url:
            rows.append(_row(a.anime_id, "banner", a.banner_url))
        if "trailer" in kinds and a.trailer_site == "youtube" and a.trailer_id:
            video_url = f"https://www.youtube.com/watch?v={a.trailer_id}"
            for frame, position in YOUTUBE_FRAMES.items():
                rows.append(
                    _row(a.anime_id, f"trailer:{frame}", youtube_frame_url(a.trailer_id, frame), video_url, position)
                )
    return pd.DataFrame(rows, columns=SCENE_COLUMNS)


def _row(anime_id: int, kind: str, image_url: str, video_url: str | None = None, position: float | None = None):
    return {
        "scene_id": f"{anime_id}:{kind}",
        "anime_id": int(anime_id),
        "kind": kind.split(":")[0],
        "image_url": image_url,
        "video_url": video_url,
        "position": position,
        "start_s": None,
        "end_s": None,
    }
