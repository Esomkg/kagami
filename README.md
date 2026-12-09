# Kagami (鏡)

Multimodal anime scene search and recommendation platform with evaluation-gated MLOps.

Describe a scene in words ("rainy rooftop fight at night") or upload a screenshot, and Kagami returns matching
scenes with the show they come from. Searches, clicks and likes feed a recommender that suggests what to watch next,
using poster art, synopsis text and viewing history together.

![Architecture](docs/architecture.png)

## Milestones

| # | Milestone | Status |
|---|---|---|
| M0 | Data foundation: AniList ingestion, Pandera contracts, DVC pipeline, CI | ✅ |
| M1 | Scene indexing + `/search` API (SigLIP embeddings, pgvector) | ✅ |
| M2 | Search evaluation gate (Recall@k, MRR, nDCG in CI) | |
| M3 | Frontend v1 (Next.js) | |
| M4 | Recommender baseline (popularity, ALS) + MLflow | |
| M5 | Multimodal two-tower recommender + LightGBM ranker, Feast | |
| M6 | AWS deployment with Terraform, ECS canary | |
| M7 | Online loop: events, A/B tests, drift, scheduled retraining | |
| M8 | LLM query rewrite and "why this?" explanations, cost control | |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q

# Rebuild the dataset and the scene index (≈2000 anime, ≈9k scene images; ~2 min ingest + ~12 min CPU embedding)
pip install -r requirements-ml.txt --extra-index-url https://download.pytorch.org/whl/cpu
dvc repro

# Serve search from the local index (NumPy store)
uvicorn kagami.api:app --port 8080
curl "localhost:8080/search?q=girl+with+a+katana+under+cherry+blossoms&k=5"
curl -F file=@screenshot.jpg "localhost:8080/search/image?k=5"

# Or serve from Postgres + pgvector
docker compose up -d
python -m kagami.index load-pg
KAGAMI_STORE=pgvector uvicorn kagami.api:app --port 8080
```

## Scene search

| Step | What happens |
|---|---|
| Scene catalogue | Per anime: AniList cover and banner art, plus YouTube's auto-generated frames of the official trailer at ~25/50/75% (`kagami/scenes/sources.py`). Local videos you own can be added with `--videos DIR`: PySceneDetect cuts them into shots and keeps one 480 px keyframe per shot. |
| Embedding | SigLIP (`google/siglip-base-patch16-224`, 768-d) embeds images; the same model embeds text queries, so text finds images and images find images. Text is padded to 64 tokens, the length SigLIP was trained with. |
| Index artefact | `data/index/` = `scenes.parquet` + `embeddings.npy` + `anime.parquet` + `manifest.json` (model, counts, skipped images, hash of the input data). Built by the `index_scenes` DVC stage. |
| Stores | `NumpyStore` (exact search in memory, default) or `PgVectorStore` (HNSW cosine index, iterative scans so filters still return k rows). Same `Hit` results from both; the store tests run against both in CI. |
| API | `GET /search?q=` text search, `POST /search/image` screenshot search, `GET /anime/{id}`, `GET /health`. Filters: `genre` (any of), `year_min`, `year_max`, `format`, `kind` (cover/banner/trailer/video). `per_anime` caps scenes per show (default 2) so one show cannot fill the page. |

## Data

| Dataset | Source | Contract |
|---|---|---|
| `data/raw/anilist_anime.jsonl` | [AniList GraphQL API](https://docs.anilist.co/), raw responses | — |
| `data/processed/anime.parquet` | Flattened: titles, cleaned synopsis, genres, tags (rank ≥ 60), scores, cover/banner/trailer references, studios | `kagami.schemas.AnimeSchema` |

- Adult titles and adult tags are excluded at query time.
- The ingest validates with Pandera (`lazy=True`, so all failures are reported together) and refuses to write invalid data.
- DVC tracks the pipeline (`dvc.yaml`, `params.yaml`) and records the hashes of every output in `dvc.lock`, so a model can
  be traced back to the exact data it was built from. Data files are not committed to Git.
- Kagami stores metadata and image URLs, not copies of artwork or video. Respect AniList's terms and rate limits.

## Layout

```
kagami/
  config.py          settings (env prefix KAGAMI_)
  schemas.py         Pandera data contracts
  ingest/            AniList client, transforms, `python -m kagami.ingest`
  scenes/            scene sources, image download cache, video shot detection
  embeddings.py      SigLIP embedder (+ FakeEmbedder for tests)
  store.py           index artefact, NumPy and pgvector stores
  index.py           `python -m kagami.index build | load-pg`
  api.py             FastAPI app
tests/               unit tests (no network, no model download; Postgres tests run when KAGAMI_TEST_PG_DSN is set)
dvc.yaml             data pipeline: ingest_anilist -> index_scenes
```
