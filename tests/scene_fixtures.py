"""Small synthetic catalogue: three shows whose scene images are solid red, green or blue."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from kagami.embeddings import FakeEmbedder
from kagami.index import embed_scenes
from kagami.store import SceneIndex

COLORS = {"red": (220, 20, 20), "green": (20, 200, 20), "blue": (20, 20, 220)}
ANIME = [
    (1, "Crimson Blade", ["Action"], 2010, "TV", "red"),
    (2, "Forest Song", ["Slice of Life", "Fantasy"], 2015, "MOVIE", "green"),
    (3, "Ocean Drift", ["Fantasy"], 2020, "TV", "blue"),
]


def anime_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "anime_id": aid,
                "title": title,
                "title_romaji": title,
                "format": fmt,
                "season_year": year,
                "genres": genres,
                "cover_url": f"https://img.example/{aid}.jpg",
                "site_url": f"https://anilist.co/anime/{aid}",
                "synopsis": f"{title} synopsis",
                "tags": [],
                "studios": [],
                "average_score": 80,
                "popularity": 1000 - aid,
            }
            for aid, title, genres, year, fmt, _ in ANIME
        ]
    )


def build_index(tmp: Path, scenes_per_anime: int = 3) -> SceneIndex:
    rows = []
    for aid, *_, color in ANIME:
        for i in range(scenes_per_anime):
            path = tmp / f"{aid}_{i}.png"
            shade = tuple(max(0, c - 15 * (i % 4)) for c in COLORS[color])
            Image.new("RGB", (160, 120), shade).save(path)
            rows.append(
                {
                    "scene_id": f"{aid}:video:{i}",
                    "anime_id": aid,
                    "kind": "video" if i else "cover",
                    "image_url": path.as_posix(),
                    "video_url": None,
                    "position": None,
                    "start_s": float(i * 10),
                    "end_s": float(i * 10 + 5),
                }
            )
    scenes, emb = embed_scenes(pd.DataFrame(rows), FakeEmbedder(), tmp / "cache")
    return SceneIndex(scenes=scenes, embeddings=emb, anime=anime_frame(), manifest={"model": "fake"})
