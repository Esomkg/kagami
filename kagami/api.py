"""Kagami search API.

uvicorn kagami.api:app --reload
"""

import io
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kagami.config import settings
from kagami.embeddings import Embedder, get_embedder
from kagami.recsys.als import AlsModel
from kagami.recsys.hybrid import HybridModel
from kagami.store import NumpyStore, PgVectorStore, SceneIndex, SearchFilters, VectorStore

log = logging.getLogger(__name__)


class AnimeRef(BaseModel):
    anime_id: int
    title: str
    title_romaji: str | None = None
    format: str | None = None
    season_year: int | None = None
    genres: list[str] = []
    cover_url: str | None = None
    site_url: str | None = None


class SceneHit(BaseModel):
    scene_id: str
    score: float
    kind: str
    image_url: str
    video_url: str | None = None
    position: float | None = None
    start_s: float | None = None
    end_s: float | None = None
    anime: AnimeRef


class SearchResponse(BaseModel):
    query: str | None
    mode: str
    count: int
    results: list[SceneHit]


class RecommendRequest(BaseModel):
    liked: list[Annotated[int, Field(gt=0)]] = Field(default=[], max_length=500)
    exclude: list[Annotated[int, Field(gt=0)]] = Field(default=[], max_length=500)
    k: int = Field(default=20, ge=1, le=100)


class Recommendation(BaseModel):
    score: float
    anime: AnimeRef


class RecommendResponse(BaseModel):
    count: int
    known: int  # liked shows the model can use
    fallback: str | None  # "popularity" when none of the liked shows are known
    model: str  # what ranked the results: hybrid | als | content | popularity
    results: list[Recommendation]


Recommender = AlsModel | HybridModel


@lru_cache
def default_store() -> VectorStore:
    if settings.store == "pgvector":
        return PgVectorStore(settings.pg_dsn)
    return NumpyStore(SceneIndex.load(settings.index_dir))


@lru_cache(maxsize=1)
def _load_recommender(manifests: tuple[tuple[Path, float], ...]) -> Recommender:
    if len(manifests) == 1:
        return AlsModel.load(manifests[0][0].parent)
    return HybridModel.load(settings.data_dir)


def default_recommender() -> Recommender | None:
    """The hybrid model when its parts are all trained, else ALS alone; reloaded whenever a stage rewrites one."""
    models = settings.data_dir / "models"
    hybrid = [models / "als", models / "two_tower", models / "ranker", settings.content_dir]
    paths = [p / "manifest.json" for p in hybrid]
    if not all(p.exists() for p in paths):
        paths = [settings.recs_model_dir / "manifest.json"]
        if not paths[0].exists():
            return None
    return _load_recommender(tuple((p, p.stat().st_mtime) for p in paths))


@lru_cache
def default_embedder() -> Embedder:
    # Queries must be embedded with the model that built the index, not whatever the setting says now.
    model = default_store().manifest().get("model", settings.embed_model)
    return get_embedder(model, settings.embed_batch_size)


def filters_dep(
    genre: Annotated[list[str], Query()] = [],  # noqa: B006
    year_min: Annotated[int | None, Query(ge=1900, le=2100)] = None,
    year_max: Annotated[int | None, Query(ge=1900, le=2100)] = None,
    format: Annotated[list[str], Query()] = [],  # noqa: B006
    kind: Annotated[list[str], Query()] = [],  # noqa: B006
) -> SearchFilters:
    return SearchFilters(genres=genre, year_min=year_min, year_max=year_max, formats=format, kinds=kind)


def _local_url(url: str) -> str:
    """Video keyframes are stored locally; expose them through the /thumbnails mount."""
    if url.startswith(("http://", "https://")):
        return url
    return f"/thumbnails/{quote(url.rsplit('/', 1)[-1])}"


class LimitUploadSize:
    """Caps POST bodies before the multipart parser spools them to disk, including chunked uploads without a length."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = settings.max_upload_mb * 1024 * 1024 + 64 * 1024  # file plus multipart framing
        too_large = HTTPException(413, f"image larger than {settings.max_upload_mb} MB")
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            response = JSONResponse({"detail": too_large.detail}, status_code=413)
            return await response(scope, receive, send)
        received = 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise too_large  # FastAPI re-raises HTTPExceptions from body parsing as they are
            return message

        await self.app(scope, limited, send)


def create_app(
    store: VectorStore | None = None, embedder: Embedder | None = None, recommender: AlsModel | None = None
) -> FastAPI:
    app = FastAPI(title="Kagami", version="0.1.0", description="Multimodal anime scene search")

    app.add_middleware(LimitUploadSize)
    # Added last so it is the outermost middleware: even the 413 above carries CORS headers.
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"])

    if settings.thumb_dir.is_dir():
        app.mount("/thumbnails", StaticFiles(directory=settings.thumb_dir), name="thumbnails")

    def get_store() -> VectorStore:
        return store or default_store()

    def get_embedder_() -> Embedder:
        return embedder or default_embedder()

    def get_recommender() -> Recommender:
        model = recommender or default_recommender()
        if model is None:
            raise HTTPException(503, "no recommender model: run `dvc repro train_als`")
        return model

    def recommendations(s: VectorStore, ranked: list[tuple[int, float]], k: int) -> list[Recommendation]:
        out = []
        for anime_id, score in ranked:
            anime = s.anime(anime_id)
            if anime is not None:  # the model may know shows the scene index doesn't have
                out.append(Recommendation(score=score, anime=AnimeRef(**anime)))
            if len(out) == k:
                break
        return out

    def run_search(vec: np.ndarray, query: str | None, mode: str, k: int, filters: SearchFilters, per_anime: int):
        hits = get_store().search(vec, k=k, filters=filters, per_anime=per_anime)
        results = [SceneHit(**{**h.to_dict(), "image_url": _local_url(h.image_url)}) for h in hits]
        return SearchResponse(query=query, mode=mode, count=len(results), results=results)

    @app.get("/health")
    def health(s: Annotated[VectorStore, Depends(get_store)], e: Annotated[Embedder, Depends(get_embedder_)]):
        return {"status": "ok", "store": s.name, "model": e.name, "scenes": s.count()}

    @app.get("/search", response_model=SearchResponse)
    def search_text(
        q: Annotated[str, Query(min_length=1, max_length=300)],
        filters: Annotated[SearchFilters, Depends(filters_dep)],
        e: Annotated[Embedder, Depends(get_embedder_)],
        k: Annotated[int, Query(ge=1, le=100)] = 24,
        per_anime: Annotated[int, Query(ge=0, le=20, description="0 = no limit")] = 2,
    ):
        vec = e.embed_texts([settings.text_query_template.format(q=q.strip())])[0]
        return run_search(vec, q, "text", k, filters, per_anime)

    @app.post("/search/image", response_model=SearchResponse)
    async def search_image(
        file: Annotated[UploadFile, File(description="A screenshot or artwork (JPEG, PNG, WebP)")],
        filters: Annotated[SearchFilters, Depends(filters_dep)],
        e: Annotated[Embedder, Depends(get_embedder_)],
        k: Annotated[int, Query(ge=1, le=100)] = 24,
        per_anime: Annotated[int, Query(ge=0, le=20)] = 2,
    ):
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"image larger than {settings.max_upload_mb} MB")
        try:
            img = Image.open(io.BytesIO(data))  # lazy: reads the header only
            if img.width * img.height > settings.max_upload_pixels:
                raise HTTPException(413, f"image larger than {settings.max_upload_pixels} pixels")
            img = img.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as err:
            raise HTTPException(400, "file is not a readable image") from err
        vec = e.embed_images([img])[0]
        return run_search(vec, None, "image", k, filters, per_anime)

    @app.get("/search/similar/{scene_id}", response_model=SearchResponse)
    def search_similar(
        scene_id: str,
        filters: Annotated[SearchFilters, Depends(filters_dep)],
        s: Annotated[VectorStore, Depends(get_store)],
        k: Annotated[int, Query(ge=1, le=100)] = 24,
        per_anime: Annotated[int, Query(ge=0, le=20)] = 2,
    ):
        """ "More like this": search with an indexed scene's stored embedding, leaving that scene out."""
        vec = s.embedding(scene_id)
        if vec is None:
            raise HTTPException(404, "scene not found")
        # excluded before per_anime capping so the seed doesn't use up a slot of its own show
        filters.exclude_scene_ids = [scene_id]
        return run_search(vec, None, "similar", k, filters, per_anime)

    @app.get("/facets")
    def facets(s: Annotated[VectorStore, Depends(get_store)]):
        """Filter options for the UI: genres with show counts, formats, scene kinds and the year range."""
        return s.facets()

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(
        req: RecommendRequest,
        s: Annotated[VectorStore, Depends(get_store)],
        m: Annotated[Recommender, Depends(get_recommender)],
    ):
        """Shows for a visitor who liked `liked`; the most popular shows when it knows none of them."""
        ranked, known = m.recommend(req.liked, req.k + 10, req.exclude)
        results = recommendations(s, ranked, req.k)
        name = "hybrid" if isinstance(m, HybridModel) else "als"
        return RecommendResponse(
            count=len(results),
            known=known,
            fallback=None if known else "popularity",
            model=name if known else "popularity",
            results=results,
        )

    @app.get("/recommend/similar/{anime_id}", response_model=RecommendResponse)
    def recommend_similar(
        anime_id: int,
        s: Annotated[VectorStore, Depends(get_store)],
        m: Annotated[Recommender, Depends(get_recommender)],
        k: Annotated[int, Query(ge=1, le=100)] = 12,
    ):
        """ "Fans also liked" (closest ALS item factors), or for a show nobody has rated yet, the closest shows by
        content (two-tower item vectors, hybrid model only)."""
        ranked = m.similar(anime_id, k + 10)
        if ranked is None:
            raise HTTPException(404, "this anime is unknown to the recommender")
        source = m.similar_source(anime_id) if isinstance(m, HybridModel) else "als"
        results = recommendations(s, ranked, k)
        return RecommendResponse(count=len(results), known=1, fallback=None, model=source, results=results)

    @app.get("/anime/{anime_id}")
    def get_anime(anime_id: int, s: Annotated[VectorStore, Depends(get_store)]):
        anime = s.anime(anime_id)
        if anime is None:
            raise HTTPException(404, "anime not found")
        scenes = s.scenes_for_anime(anime_id)
        for sc in scenes:
            sc["image_url"] = _local_url(sc["image_url"])
        return {"anime": anime, "scenes": scenes}

    return app


app = create_app()
