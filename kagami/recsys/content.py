"""Content features for every catalogue show, rated or not: what the recommender knows before anyone watches it.

    python -m kagami.recsys.content    # DVC stage `content_features` -> data/features/content

Blocks (concatenated, each L2- or range-normalised):
- image: mean SigLIP embedding of the show's indexed scenes (key art, banner, trailer frames), from data/index
- text:  sentence embedding of title, genres, tags and synopsis
- meta:  genres and the most common tags (multi-hot), format (one-hot), year, AniList popularity and score
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kagami.config import settings

log = logging.getLogger("kagami.recsys.content")

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FORMATS = ["TV", "TV_SHORT", "MOVIE", "OVA", "ONA", "SPECIAL", "MUSIC"]


@dataclass
class ContentFeatures:
    anime_ids: np.ndarray  # sorted
    matrix: np.ndarray  # shows x features, float32
    blocks: dict[str, list[int]]  # name -> [start, end) columns
    manifest: dict

    def block(self, name: str) -> np.ndarray:
        lo, hi = self.blocks[name]
        return self.matrix[:, lo:hi]

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "features.npy", self.matrix)
        np.save(out / "anime_ids.npy", self.anime_ids)
        (out / "manifest.json").write_text(json.dumps({**self.manifest, "blocks": self.blocks}, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> ContentFeatures:
        manifest = json.loads((path / "manifest.json").read_text())
        blocks = manifest.pop("blocks")
        return cls(np.load(path / "anime_ids.npy"), np.load(path / "features.npy"), blocks, manifest)


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def image_block(anime_ids: np.ndarray, scenes: pd.DataFrame, embeddings: np.ndarray) -> np.ndarray:
    """Mean scene embedding per show; zeros for a show without indexed scenes."""
    pos = np.searchsorted(anime_ids, scenes["anime_id"].to_numpy())
    ok = (pos < len(anime_ids)) & (anime_ids[pos.clip(0, len(anime_ids) - 1)] == scenes["anime_id"].to_numpy())
    out = np.zeros((len(anime_ids), embeddings.shape[1]), np.float32)
    np.add.at(out, pos[ok], embeddings[ok])
    return _unit(out)


def describe(row) -> str:
    synopsis = re.sub(r"<[^>]+>|\(Source:[^)]*\)", " ", row.synopsis or "")
    parts = [
        f"{row.title}.",
        f"Genres: {', '.join(row.genres)}." if len(row.genres) else "",
        f"Tags: {', '.join(list(row.tags)[:12])}." if len(row.tags) else "",
        re.sub(r"\s+", " ", synopsis).strip(),
    ]
    return " ".join(p for p in parts if p)


def text_block(anime: pd.DataFrame, model: str = TEXT_MODEL) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, device="cpu")
    texts = [describe(r) for r in anime.itertuples()]
    return encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def meta_block(anime: pd.DataFrame, n_tags: int) -> tuple[np.ndarray, list[str]]:
    genres = sorted({g for gs in anime["genres"] for g in gs})
    tags = pd.Series([t for ts in anime["tags"] for t in ts]).value_counts().index[:n_tags].tolist()
    vocab = [f"genre:{g}" for g in genres] + [f"tag:{t}" for t in tags] + [f"format:{f}" for f in FORMATS]
    col = {v: i for i, v in enumerate(vocab)}
    hot = np.zeros((len(anime), len(vocab)), np.float32)
    for row, a in enumerate(anime.itertuples()):
        for v in [f"genre:{g}" for g in a.genres] + [f"tag:{t}" for t in a.tags] + [f"format:{a.format}"]:
            if v in col:
                hot[row, col[v]] = 1.0
    year = anime["season_year"].astype("float32")
    year = year.fillna(year.median()).to_numpy(np.float32)
    pop = np.log1p(anime["popularity"].astype("float32").fillna(0).to_numpy(np.float32))
    score = anime["average_score"].astype("float32")
    score = score.fillna(score.median()).to_numpy(np.float32)
    numeric = np.stack([(year - 2000) / 20, (pop - pop.mean()) / (pop.std() + 1e-9), (score - 70) / 10], axis=1).astype(
        np.float32
    )
    return np.hstack([hot, numeric]), [*vocab, "year", "log_popularity", "score"]


def build(
    anime: pd.DataFrame, scenes: pd.DataFrame, embeddings: np.ndarray, text: np.ndarray, n_tags: int = 150
) -> ContentFeatures:
    anime = anime.sort_values("anime_id").reset_index(drop=True)
    ids = anime["anime_id"].to_numpy()
    meta, columns = meta_block(anime, n_tags)
    parts = {"image": image_block(ids, scenes, embeddings), "text": text, "meta": meta}
    blocks, start = {}, 0
    for name, m in parts.items():
        blocks[name] = [start, start + m.shape[1]]
        start += m.shape[1]
    return ContentFeatures(ids, np.hstack(list(parts.values())).astype(np.float32), blocks, {"meta_columns": columns})


def run(text_model: str = TEXT_MODEL, n_tags: int = 150) -> ContentFeatures:
    anime = pd.read_parquet(settings.processed_dir / "anime.parquet").sort_values("anime_id").reset_index(drop=True)
    scenes = pd.read_parquet(settings.index_dir / "scenes.parquet")
    embeddings = np.load(settings.index_dir / "embeddings.npy")
    text = text_block(anime, text_model)
    feats = build(anime, scenes, embeddings, text, n_tags)
    image_model = json.loads((settings.index_dir / "manifest.json").read_text()).get("model")
    feats.manifest.update({"text_model": text_model, "image_model": image_model})
    feats.save(settings.content_dir)
    log.info("content features %s for %d shows -> %s", feats.matrix.shape, len(feats.anime_ids), settings.content_dir)
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text-model", default=TEXT_MODEL)
    parser.add_argument("--tags", type=int, default=150, help="most common AniList tags to one-hot encode")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run(args.text_model, args.tags)


if __name__ == "__main__":
    main()
