"""Kagami search API.

uvicorn kagami.api:app --reload
"""

import io
import logging
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kagami.config import settings
from kagami.embeddings import Embedder, get_embedder
from kagami.events import VISITOR_ID, EventBatch, EventSink, default_sink, record
from kagami.experiments import CONTROL, assign
from kagami.explain import Explainer
from kagami.llm import LLM, LLMGuard, build_llm
from kagami.online import OnlineFeatures, default_online
from kagami.recsys.als import AlsModel
from kagami.recsys.hybrid import HybridModel
from kagami.rewrite import fused_vector
from kagami.rewrite import rewrite as rewrite_query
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
    rewrites: list[str] = []  # LLM rewrites searched alongside the query (text search with rewrite=true)


class ExplainRequest(BaseModel):
    anime_id: int = Field(gt=0)
    liked: list[Annotated[int, Field(gt=0)]] = Field(default=[], max_length=500)


class ExplainResponse(BaseModel):
    anime_id: int
    reason: str
    because: str | None  # the liked show the reason refers to
    source: str  # llm | template


class RecommendRequest(BaseModel):
    liked: list[Annotated[int, Field(gt=0)]] = Field(default=[], max_length=500)
    exclude: list[Annotated[int, Field(gt=0)]] = Field(default=[], max_length=500)
    k: int = Field(default=20, ge=1, le=100)
    # anonymous id the frontend keeps in localStorage: picks the A/B arm and the visitor's online features
    visitor_id: Annotated[str, Field(pattern=VISITOR_ID)] | None = None


class Recommendation(BaseModel):
    score: float
    anime: AnimeRef


class RecommendResponse(BaseModel):
    count: int
    known: int  # liked shows the model can use
    fallback: str | None  # "popularity" when none of the liked shows are known
    model: str  # what ranked the results: hybrid | als | content | popularity
    results: list[Recommendation]
    request_id: str | None = None  # echo it with clicks on these results
    experiment: str | None = None
    variant: str | None = None  # the visitor's A/B arm: als | hybrid
    from_clicks: int = 0  # recently clicked shows (online features) used alongside the likes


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


def _client_ip(request: Request) -> str:
    if settings.trusted_proxies > 0:
        xff = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            return parts[max(0, len(parts) - settings.trusted_proxies)]
    return request.client.host if request.client else "unknown"


class EventsRateLimiter:
    """Bounds /events volume and distinct visitor_ids per client IP to limit forged training feedback."""

    def __init__(
        self,
        max_requests: int = 60,
        window_s: float = 60.0,
        max_visitors: int = 20,
        visitor_window_s: float = 3600.0,
        max_clients: int = 10_000,
    ) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self.max_visitors = max_visitors
        self.visitor_window_s = visitor_window_s
        self.max_clients = max_clients
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}
        self._visitors: dict[str, dict[str, float]] = {}

    def allow(self, client_ip: str, visitor_id: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            if self.max_requests > 0:
                if len(self._requests) >= self.max_clients and client_ip not in self._requests:
                    cutoff = now - self.window_s
                    self._requests = {ip: ts for ip, ts in self._requests.items() if ts and ts[-1] > cutoff}
                    if len(self._requests) >= self.max_clients:
                        self._requests.pop(next(iter(self._requests)))
                hits = self._requests.setdefault(client_ip, deque())
                cutoff = now - self.window_s
                while hits and hits[0] <= cutoff:
                    hits.popleft()
                if len(hits) >= self.max_requests:
                    return False

            if self.max_visitors > 0:
                if len(self._visitors) >= self.max_clients and client_ip not in self._visitors:
                    vcutoff = now - self.visitor_window_s
                    self._visitors = {
                        ip: seen for ip, seen in self._visitors.items() if any(t > vcutoff for t in seen.values())
                    }
                    if len(self._visitors) >= self.max_clients:
                        self._visitors.pop(next(iter(self._visitors)))
                seen = self._visitors.setdefault(client_ip, {})
                vcutoff = now - self.visitor_window_s
                for vid in [vid for vid, t in seen.items() if t <= vcutoff]:
                    del seen[vid]
                if visitor_id not in seen and len(seen) >= self.max_visitors:
                    return False

            if self.max_requests > 0:
                self._requests[client_ip].append(now)
            if self.max_visitors > 0:
                self._visitors[client_ip][visitor_id] = now
            return True


def create_app(
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    recommender: AlsModel | None = None,
    sink: EventSink | None = None,
    online: OnlineFeatures | None = None,
    events_limiter: EventsRateLimiter | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    event_sink = sink or default_sink()
    guard = LLMGuard(llm if llm is not None else build_llm())
    explainer: list[Explainer] = []

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if hasattr(event_sink, "close"):
            event_sink.close()

    app = FastAPI(title="Kagami", version="0.1.0", description="Multimodal anime scene search", lifespan=lifespan)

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

    limiter = events_limiter or EventsRateLimiter(
        max_requests=settings.events_rate_limit,
        max_visitors=settings.events_max_visitors_per_ip,
    )

    def get_online() -> OnlineFeatures | None:
        return online or default_online()

    def log_events(records: list[dict]) -> None:
        try:
            event_sink.write(records)
        except Exception:  # events are best-effort: never fail the visitor's request over them
            log.exception("could not write %d events", len(records))

    def update_online(visitor_id: str, events: list[dict]) -> None:
        store_ = get_online()
        if store_ is None:
            return
        try:
            store_.update(visitor_id, events)
        except Exception:
            log.exception("could not update online features")

    def arm(visitor_id: str | None, m: Recommender) -> tuple[str | None, str | None]:
        """The visitor's experiment arm; only while both arms exist (a hybrid model with its ALS inside)."""
        if not visitor_id or not settings.recs_experiment or not isinstance(m, HybridModel):
            return None, None
        return settings.recs_experiment, assign(visitor_id, settings.recs_experiment, settings.recs_treatment_share)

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
        return {
            "status": "ok",
            "store": s.name,
            "model": e.name,
            "scenes": s.count(),
            "events": event_sink.name,
            "llm": guard.stats()["provider"],
        }

    @app.get("/search", response_model=SearchResponse)
    def search_text(
        q: Annotated[str, Query(min_length=1, max_length=300)],
        filters: Annotated[SearchFilters, Depends(filters_dep)],
        e: Annotated[Embedder, Depends(get_embedder_)],
        request: Request,
        k: Annotated[int, Query(ge=1, le=100)] = 24,
        per_anime: Annotated[int, Query(ge=0, le=20, description="0 = no limit")] = 2,
        rewrite: Annotated[bool, Query(description="also search LLM rewrites of the query")] = False,
    ):
        rewrites = rewrite_query(guard, q, _client_ip(request)) if rewrite else []
        vec = fused_vector(e, q.strip(), rewrites, settings.text_query_template)
        resp = run_search(vec, q, "text", k, filters, per_anime)
        resp.rewrites = rewrites
        return resp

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
        tasks: BackgroundTasks,
    ):
        """Shows for a visitor who liked `liked` (plus what they clicked recently, when online features are on);
        the most popular shows when it knows none of them. With a `visitor_id`, the A/B arm picks the model."""
        experiment, variant = arm(req.visitor_id, m)
        model = m.als if variant == CONTROL else m
        activity = None
        if req.visitor_id and (store_ := get_online()) is not None:
            try:
                activity = store_.get(req.visitor_id)
            except Exception:
                log.exception("could not read online features")
        clicked = [a for a in activity.recent_clicks[:10] if a not in req.liked] if activity else []
        ranked, known = model.recommend(req.liked + clicked, req.k + 10, req.exclude)
        results = recommendations(s, ranked, req.k)
        name = ("hybrid" if isinstance(model, HybridModel) else "als") if known else "popularity"
        request_id = uuid.uuid4().hex
        if req.visitor_id:
            shown = [r.anime.anime_id for r in results]
            exposure = {
                "type": "recommend",
                "surface": "for_you",
                "anime_ids": shown,
                "request_id": request_id,
                "model": name,
            }
            tasks.add_task(log_events, [record(req.visitor_id, exposure, experiment, variant)])
        return RecommendResponse(
            count=len(results),
            known=known,
            fallback=None if known else "popularity",
            model=name,
            results=results,
            request_id=request_id,
            experiment=experiment,
            variant=variant,
            from_clicks=len(clicked),
        )

    def get_explainer(s: VectorStore) -> Explainer:
        if not explainer:
            df = getattr(s, "anime_df", None)
            if df is None:
                import pandas as pd

                df = pd.read_parquet(settings.index_dir / "anime.parquet")
            explainer.append(Explainer(guard, df.to_dict("records")))
        return explainer[0]

    @app.post("/recommend/explain", response_model=ExplainResponse)
    def explain(req: ExplainRequest, request: Request, s: Annotated[VectorStore, Depends(get_store)]):
        """One sentence on why `anime_id` was recommended to someone who liked `liked`. Grounded in catalogue facts;
        a template from shared genres/tags when the LLM is off, over budget, rate-limited or not grounded."""
        out = get_explainer(s).explain(req.anime_id, req.liked, _client_ip(request))
        if out is None:
            raise HTTPException(404, f"unknown anime {req.anime_id}")
        return ExplainResponse(anime_id=out.anime_id, reason=out.reason, because=out.because, source=out.source)

    @app.get("/llm/usage")
    def llm_usage():
        """Today's LLM calls, cache hits, tokens against the budget and estimated cost (this API process)."""
        return guard.stats()

    @app.post("/events", status_code=202)
    def events(batch: EventBatch, request: Request, tasks: BackgroundTasks):
        """Searches, clicks and likes from the frontend. Stored for retraining, A/B analysis and drift checks."""
        if not limiter.allow(_client_ip(request), batch.visitor_id):
            raise HTTPException(429, "too many events")
        experiment, variant = None, None
        if settings.recs_experiment:
            experiment = settings.recs_experiment
            variant = assign(batch.visitor_id, experiment, settings.recs_treatment_share)
        raw = [e.model_dump() for e in batch.events]
        tasks.add_task(log_events, [record(batch.visitor_id, e, experiment, variant) for e in raw])
        tasks.add_task(update_online, batch.visitor_id, raw)
        return {"accepted": len(raw)}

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
