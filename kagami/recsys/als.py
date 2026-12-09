"""ALS collaborative filtering (implicit-feedback matrix factorisation) and the model artefact the API serves.

    python -m kagami.recsys.als --factors 64 ...   # DVC stage `train_als`: fits all ratings into data/models/als

A user's list entries are implicit feedback: every show on the list is a positive, weighted by its score
(`weighting=rating`) or not (`binary`). The API has no user ids, only the shows a visitor liked, so it folds the
visitor in: it solves the same least-squares step ALS uses for a user against the frozen item factors.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from kagami.config import settings

log = logging.getLogger("kagami.recsys.als")


@dataclass
class AlsParams:
    factors: int = 64
    regularization: float = 0.05
    alpha: float = 10.0
    iterations: int = 15
    weighting: str = "rating"  # rating | binary
    seed: int = 0


def weights(rating: np.ndarray, weighting: str) -> np.ndarray:
    """Confidence before `alpha`. Unscored entries (0) count like a middling score."""
    if weighting == "binary":
        return np.ones(len(rating), np.float32)
    if weighting == "rating":
        return np.where(rating == 0, 5, rating).astype(np.float32) / 10
    raise ValueError(f"unknown weighting {weighting!r}")


@dataclass
class Interactions:
    user_ids: np.ndarray
    anime_ids: np.ndarray
    matrix: sparse.csr_matrix  # users x shows, confidence weights

    @classmethod
    def from_ratings(cls, df: pd.DataFrame, weighting: str, anime_ids: np.ndarray | None = None) -> Interactions:
        users, u = np.unique(df["user_id"].to_numpy(), return_inverse=True)
        anime_ids = np.unique(df["anime_id"].to_numpy()) if anime_ids is None else anime_ids
        i = np.searchsorted(anime_ids, df["anime_id"].to_numpy())
        m = sparse.csr_matrix(
            (weights(df["rating"].to_numpy(), weighting), (u, i)), shape=(len(users), len(anime_ids)), dtype=np.float32
        )
        return cls(users, anime_ids, m)


def fit(matrix: sparse.csr_matrix, p: AlsParams) -> tuple[np.ndarray, np.ndarray]:
    """(user_factors, item_factors)."""
    from implicit.cpu.als import AlternatingLeastSquares
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1, "blas"):  # implicit parallelises itself; threaded BLAS on top of that is slower
        model = AlternatingLeastSquares(
            factors=p.factors,
            regularization=p.regularization,
            alpha=p.alpha,
            iterations=p.iterations,
            random_state=p.seed,
        )
        model.fit(matrix, show_progress=False)
    return np.asarray(model.user_factors), np.asarray(model.item_factors)


@dataclass
class AlsModel:
    anime_ids: np.ndarray  # sorted
    item_factors: np.ndarray
    popularity: np.ndarray  # users with the show on their list
    params: AlsParams

    def __post_init__(self):
        self.item_factors = np.asarray(self.item_factors, np.float32)
        self.yty = self.item_factors.T @ self.item_factors
        norms = np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        self.unit = self.item_factors / np.maximum(norms, 1e-9)

    @classmethod
    def train(cls, df: pd.DataFrame, p: AlsParams) -> AlsModel:
        inter = Interactions.from_ratings(df, p.weighting)
        _, items = fit(inter.matrix, p)
        return cls(inter.anime_ids, items, np.diff(inter.matrix.tocsc().indptr), p)

    def positions(self, anime_ids: list[int]) -> np.ndarray:
        ids = np.asarray(anime_ids, np.int64)
        pos = np.searchsorted(self.anime_ids, ids).clip(0, len(self.anime_ids) - 1)
        return pos[self.anime_ids[pos] == ids]

    def fold_in(self, pos: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        """x_u = (YᵀY + λI + Σ (c−1) y yᵀ)⁻¹ Σ c y, the ALS user step (as in implicit's least_squares)."""
        y = self.item_factors[pos]
        c = self.params.alpha * confidence.astype(np.float32)
        a = self.yty + self.params.regularization * np.eye(len(self.yty), dtype=np.float32) + (y.T * (c - 1)) @ y
        return np.linalg.solve(a, y.T @ c)

    def recommend(self, liked: list[int], k: int, exclude: list[int] = ()) -> tuple[list[tuple[int, float]], int]:
        """Top-k (anime_id, score) for a visitor who liked `liked`, and how many of those the model knows.
        Falls back to popularity when it knows none of them."""
        pos = np.unique(self.positions(liked))
        if len(pos):
            like = weights(np.array([10]), self.params.weighting)[0]
            scores = self.item_factors @ self.fold_in(pos, np.full(len(pos), like))
        else:
            scores = self.popularity.astype(np.float32)
        scores[np.concatenate([pos, self.positions(list(exclude))]).astype(int)] = -np.inf
        return self._top(scores, k), len(pos)

    def similar(self, anime_id: int, k: int) -> list[tuple[int, float]] | None:
        """Shows whose item factors are closest (cosine): "fans also liked". None if the show is unknown."""
        pos = self.positions([anime_id])
        if not len(pos):
            return None
        scores = self.unit @ self.unit[pos[0]]
        scores[pos[0]] = -np.inf
        return self._top(scores, k)

    def _top(self, scores: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, int(np.isfinite(scores).sum()))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.array([], int)
        top = top[np.argsort(-scores[top])]
        return [(int(self.anime_ids[i]), float(scores[i])) for i in top]

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "item_factors.npy", self.item_factors)
        pd.DataFrame({"anime_id": self.anime_ids, "popularity": self.popularity}).to_parquet(out / "items.parquet")
        (out / "manifest.json").write_text(json.dumps({"params": asdict(self.params)}, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> AlsModel:
        items = pd.read_parquet(path / "items.parquet")
        manifest = json.loads((path / "manifest.json").read_text())
        return cls(
            items["anime_id"].to_numpy(),
            np.load(path / "item_factors.npy"),
            items["popularity"].to_numpy(),
            AlsParams(**manifest["params"]),
        )


def params_arg_parser(parser: argparse.ArgumentParser) -> None:
    for name, default in asdict(AlsParams()).items():
        parser.add_argument(f"--{name}", type=type(default), default=default)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    params_arg_parser(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = AlsParams(**{k: getattr(args, k) for k in asdict(AlsParams())})
    df = pd.read_parquet(settings.processed_dir / "interactions.parquet")
    model = AlsModel.train(df, p)
    model.save(settings.recs_model_dir)
    log.info("trained ALS on %d ratings, %d shows: %s", len(df), len(model.anime_ids), p)


if __name__ == "__main__":
    main()
