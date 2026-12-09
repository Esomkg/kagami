"""Two-tower recommender over content features: it can score any catalogue show, including ones nobody has rated.

    python -m kagami.recsys.two_tower    # DVC stage `train_two_tower`: fits all ratings -> data/models/two_tower

Item tower: MLP over a show's content features (SigLIP image, synopsis text, metadata) -> unit vector.
User tower: confidence-weighted mean of the item vectors of the shows on a list, plus a residual MLP -> unit vector.
Score: cosine(user, item) / temperature. Training masks a random `mask_frac` of each list and maximises the softmax
likelihood of the masked shows over the whole catalogue (a content-based take on Mult-DAE). Torch is only needed
for training; the saved model is plain NumPy, so the API scores without it.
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
from scipy.special import erf

from kagami.config import settings
from kagami.recsys.als import Interactions, weights
from kagami.recsys.content import ContentFeatures

log = logging.getLogger("kagami.recsys.two_tower")


@dataclass
class TwoTowerParams:
    dim: int = 128
    hidden: int = 512
    epochs: int = 6
    batch: int = 2048
    lr: float = 0.002
    temperature: float = 0.05
    dropout: float = 0.2
    mask_frac: float = 0.2
    weighting: str = "rating"
    seed: int = 0


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@dataclass
class TwoTowerModel:
    anime_ids: np.ndarray  # sorted, the whole catalogue
    item_vectors: np.ndarray  # unit rows
    user_mlp: dict[str, np.ndarray]  # w1, b1, w2, b2 (torch Linear layout: out x in)
    params: TwoTowerParams

    def user_vectors(self, inputs: sparse.csr_matrix | np.ndarray) -> np.ndarray:
        """inputs: users x catalogue confidence weights -> unit user vectors."""
        x = inputs @ self.item_vectors
        mass = np.asarray(inputs.sum(axis=1)).reshape(-1, 1)
        pooled = np.asarray(x) / np.maximum(mass, 1e-6)
        m = self.user_mlp
        hidden = _gelu(pooled @ m["w1"].T + m["b1"])
        return _unit(pooled + hidden @ m["w2"].T + m["b2"]).astype(np.float32)

    def scores(self, inputs: sparse.csr_matrix | np.ndarray) -> np.ndarray:
        return self.user_vectors(inputs) @ self.item_vectors.T

    def positions(self, anime_ids: list[int]) -> np.ndarray:
        ids = np.asarray(anime_ids, np.int64)
        pos = np.searchsorted(self.anime_ids, ids).clip(0, len(self.anime_ids) - 1)
        return pos[self.anime_ids[pos] == ids]

    def liked_vector(self, liked: list[int]) -> np.ndarray:
        """One row of `inputs` for a visitor who liked `liked` (each like counts as a 10/10)."""
        row = np.zeros((1, len(self.anime_ids)), np.float32)
        row[0, np.unique(self.positions(liked))] = weights(np.array([10]), self.params.weighting)[0]
        return row

    def similar(self, anime_id: int, k: int) -> list[tuple[int, float]] | None:
        pos = self.positions([anime_id])
        if not len(pos):
            return None
        scores = self.item_vectors @ self.item_vectors[pos[0]]
        scores[pos[0]] = -np.inf
        top = np.argsort(-scores)[:k]
        return [(int(self.anime_ids[i]), float(scores[i])) for i in top]

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "model.npz", anime_ids=self.anime_ids, item_vectors=self.item_vectors, **self.user_mlp)
        (out / "manifest.json").write_text(json.dumps({"params": asdict(self.params)}, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> TwoTowerModel:
        z = np.load(path / "model.npz")
        params = TwoTowerParams(**json.loads((path / "manifest.json").read_text())["params"])
        return cls(z["anime_ids"], z["item_vectors"], {k: z[k] for k in ("w1", "b1", "w2", "b2")}, params)


def train(matrix: sparse.csr_matrix, features: ContentFeatures, p: TwoTowerParams) -> TwoTowerModel:
    """matrix: users x catalogue (features.anime_ids order) confidence weights."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(p.seed)
    rng = np.random.default_rng(p.seed)
    feats = torch.from_numpy(features.matrix)
    item_tower = nn.Sequential(
        nn.Linear(feats.shape[1], p.hidden), nn.GELU(), nn.Dropout(p.dropout), nn.Linear(p.hidden, p.dim)
    )
    user_mlp = nn.Sequential(nn.Linear(p.dim, p.dim), nn.GELU(), nn.Linear(p.dim, p.dim))
    params = [*item_tower.parameters(), *user_mlp.parameters()]
    opt = torch.optim.AdamW(params, lr=p.lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(p.seed)

    def users(xin: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        pooled = (xin @ v) / xin.sum(1, keepdim=True).clamp(min=1e-6)
        return F.normalize(pooled + user_mlp(pooled), dim=1)

    item_tower.train()
    for epoch in range(p.epochs):
        order, total, steps = rng.permutation(matrix.shape[0]), 0.0, 0
        for start in range(0, len(order), p.batch):
            x = torch.from_numpy(matrix[order[start : start + p.batch]].toarray())
            on = x > 0
            masked = (torch.rand(x.shape, generator=gen) < p.mask_frac) & on
            xin, target = x * (on & ~masked), x * masked
            keep = (target.sum(1) > 0) & (xin.sum(1) > 0)
            xin, target = xin[keep], target[keep]
            v = F.normalize(item_tower(feats), dim=1)
            logits = (users(xin, v) @ v.T / p.temperature).masked_fill(xin > 0, -1e9)
            loss = -(F.log_softmax(logits, 1) * target).sum(1).div(target.sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, steps = total + loss.item(), steps + 1
        log.info("epoch %d loss %.4f", epoch, total / max(steps, 1))

    item_tower.eval()
    with torch.no_grad():
        v = F.normalize(item_tower(feats), dim=1).numpy()
    lin1, lin2 = user_mlp[0], user_mlp[2]
    mlp = {
        "w1": lin1.weight.detach().numpy(),
        "b1": lin1.bias.detach().numpy(),
        "w2": lin2.weight.detach().numpy(),
        "b2": lin2.bias.detach().numpy(),
    }
    return TwoTowerModel(features.anime_ids, v.astype(np.float32), mlp, p)


def interactions(df: pd.DataFrame, features: ContentFeatures, weighting: str) -> Interactions:
    """Ratings as users x catalogue; shows outside the catalogue are dropped."""
    df = df[np.isin(df["anime_id"].to_numpy(), features.anime_ids)]
    return Interactions.from_ratings(df, weighting, features.anime_ids)


def params_arg_parser(parser: argparse.ArgumentParser) -> None:
    for name, default in asdict(TwoTowerParams()).items():
        parser.add_argument(f"--{name}", type=type(default), default=default)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    params_arg_parser(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = TwoTowerParams(**{k: getattr(args, k) for k in asdict(TwoTowerParams())})
    features = ContentFeatures.load(settings.content_dir)
    df = pd.read_parquet(settings.processed_dir / "interactions.parquet")
    model = train(interactions(df, features, p.weighting).matrix, features, p)
    model.save(settings.data_dir / "models" / "two_tower")
    log.info("trained two-tower on %d ratings over %d shows: %s", len(df), len(model.anime_ids), p)


if __name__ == "__main__":
    main()
