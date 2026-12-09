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
| M2 | Search evaluation gate (precision@10, nDCG@10, hit@k, MRR in CI) | ✅ |
| M3 | Frontend v1 (Next.js) | ✅ |
| M4 | Recommender baseline (popularity, ALS) + MLflow | ✅ |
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

## Frontend

`web/` is a Next.js 15 + Tailwind CSS + Framer Motion app: text search, drag/paste/upload screenshot search,
filters, a show drawer with every indexed scene, and "more like this" from any scene. See [web/README.md](web/README.md).

```bash
uvicorn kagami.api:app --port 8080 &
cd web && npm ci && npm run dev   # http://localhost:3000
```

## Search evaluation

`dvc repro` ends with the `evaluate` stage (`kagami/evaluate.py`), which scores the index at show level:

| Task | How relevance is defined | Metrics | SigLIP-base |
|---|---|---|---|
| Text → show | 40 visual queries in `evals/search_queries.yaml`; a show is relevant if it carries the query's AniList tag or genre | precision@10, nDCG@10, lift@10 | 0.378, 0.408, 11.2× |
| Image → show | 300 trailer frames, each removed from the index and used as the query; the show's other images must be found | hit@1, hit@10, MRR | 0.093, 0.203, 0.125 |

`metrics/search.json` is committed. CI runs `python -m kagami.evaluate check`, which fails when the metrics were computed on a
different index or query set than `dvc.lock` records, fall below `evals/thresholds.yaml`, or drop more than 0.03 below
`evals/baseline.json`. The eval also compares query templates: wrapping queries as "an anime screenshot of …" lowered
precision@10 from 0.378 to 0.328, so queries are embedded as typed.

## Recommender

`dvc repro` also trains a collaborative-filtering baseline from public MyAnimeList lists:

| Stage | What it does |
|---|---|
| `ingest_ratings` | Downloads the [User-Animelist-Dataset](https://huggingface.co/datasets/mramazan/User-Animelist-Dataset) (CC BY 4.0, pinned revision, cached in `data/cache/ratings/`), joins it to the catalogue by MAL id, samples 100k users with ≥10 list entries → `data/processed/ratings.parquet` (8.5M rows, 1,900 shows) |
| `train_als` | Implicit-feedback ALS (`implicit`, 64 factors): every list entry is a positive, weighted by its score; unscored entries count as a 5 → `data/models/als` |
| `evaluate_recs` | Holds out 20% of each user's 8+ rated shows, ranks the rest of the catalogue, and compares ALS with a most-popular baseline → `metrics/recs.json` |

| Metric (@20, 20k test users) | ALS | Popularity |
|---|---|---|
| recall | 0.546 | 0.285 |
| nDCG | 0.458 | 0.221 |
| hit rate | 0.928 | 0.726 |
| catalogue coverage | 0.781 | 0.081 |

CI runs `python -m kagami.recsys.evaluate check`: metrics must match the data and params in `dvc.lock`, clear
`evals/recs_thresholds.yaml` (including ALS nDCG ≥ 1.5× popularity) and stay within 0.02 of `evals/recs_baseline.json`.
`python -m kagami.recsys.evaluate tune --grid '{"factors": [32, 64, 128]}'` grid-searches on a validation split; with
`requirements-ml.txt` installed, tuning and eval runs are logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

The API serves the model:

```bash
curl -X POST localhost:8080/recommend -H 'content-type: application/json' -d '{"liked": [9253, 1535], "k": 10}'   # Steins;Gate, Death Note
curl "localhost:8080/recommend/similar/21?k=10"   # fans of ONE PIECE also liked
```

`/recommend` folds the liked shows into a user vector at request time, so it works for anonymous visitors; with no
known likes it returns the most popular shows (`"fallback": "popularity"`). The frontend keeps likes in
localStorage and shows "For you" on the home page and "Fans also liked" in the show drawer.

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
  evaluate.py        offline search eval + CI gate
  recsys/            ratings ingestion, ALS model, recommender eval + CI gate
tests/               unit tests (no network, no model download; Postgres tests run when KAGAMI_TEST_PG_DSN is set)
dvc.yaml             pipelines: ingest_anilist -> index_scenes -> evaluate; ingest_ratings -> train_als -> evaluate_recs
web/                 Next.js frontend
evals/               search queries, thresholds and baselines for the search and recommender gates
```
