"""Image and text encoders that map into one shared vector space."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np
from PIL import Image


class Embedder(Protocol):
    name: str
    dim: int

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


class SiglipEmbedder:
    """SigLIP dual encoder (Hugging Face transformers, CPU by default)."""

    def __init__(self, model_name: str, batch_size: int = 32, device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.name = model_name
        self.batch_size = batch_size
        self.device = device
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        text_cfg = self.model.config.text_config
        self.dim = int(getattr(text_cfg, "projection_size", None) or text_cfg.hidden_size)  # absent before 4.47

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        out = []
        with self._torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                inputs = self.processor(images=images[i : i + self.batch_size], return_tensors="pt").to(self.device)
                out.append(self.model.get_image_features(**inputs).cpu().numpy())
        return l2_normalize(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = []
        with self._torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                # SigLIP was trained on text padded to 64 tokens; other padding degrades retrieval.
                inputs = self.processor(
                    text=texts[i : i + self.batch_size],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                out.append(self.model.get_text_features(**inputs).cpu().numpy())
        return l2_normalize(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)


COLOR_WORDS = {"red": 0, "green": 1, "blue": 2}


class FakeEmbedder:
    """Deterministic, dependency-free embedder for tests and offline development.

    Images map to their mean RGB colour; texts mentioning red/green/blue map to that colour axis,
    so "a red scene" retrieves mostly red images. Other words add small hash-based noise dimensions.
    """

    name = "fake"
    dim = 8

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        vecs = np.zeros((len(images), self.dim), np.float32)
        for i, img in enumerate(images):
            vecs[i, :3] = np.asarray(img.convert("RGB").resize((8, 8))).reshape(-1, 3).mean(0) / 255.0
            vecs[i, 3] = 0.05
        return l2_normalize(vecs)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                if word in COLOR_WORDS:
                    vecs[i, COLOR_WORDS[word]] += 1.0
                else:
                    vecs[i, 3 + int(hashlib.md5(word.encode()).hexdigest(), 16) % (self.dim - 3)] += 0.1
        return l2_normalize(vecs)


def get_embedder(model_name: str, batch_size: int = 32) -> Embedder:
    if model_name == "fake":
        return FakeEmbedder()
    return SiglipEmbedder(model_name, batch_size=batch_size)
