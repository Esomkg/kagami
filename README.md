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
| M5 | Multimodal two-tower recommender + LightGBM ranker, cold-start gate | ✅ |
| M6 | AWS deployment with Terraform, ECS canary | ✅ |
| M7 | Online loop: events, Feast online features, A/B tests, drift, scheduled retraining | ✅ |
| M8 | LLM query rewrite and "why this?" explanations, cost control | ✅ |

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

## Hybrid recommender

ALS only knows shows that are in somebody's list, so it can never recommend a new release. M5 adds a content
model that can score any catalogue show and a ranker that combines both:

| Stage | What it does |
|---|---|
| `content_features` | Per show: mean SigLIP embedding of its indexed scenes (poster, banner, trailer frames), a MiniLM sentence embedding of title + genres + tags + synopsis, and genres/tags/format/year/AniList popularity → `data/features/content` |
| `train_two_tower` | Item tower: MLP over the content features. User tower: weighted mean of the item vectors of a list + residual MLP. Trained (PyTorch, CPU, ~4 min) to predict randomly masked list entries with a softmax over the whole catalogue → `data/models/two_tower`, saved as plain NumPy |
| `train_ranker` | Retrains ALS and the two-tower model on an eval split, fits a LightGBM lambdarank model on the top-50 ALS ∪ top-50 two-tower candidates of 20k separate users, and evaluates everything → `data/models/ranker`, `metrics/hybrid.json` |

The eval removes all ratings of 190 random rated shows ("cold", like a new release); the 100 shows nobody rated join
the cold pool as distractors. It scores three views (nDCG@20, ~20k test users):

| View | Popularity | ALS | Two-tower | Hybrid | Hybrid + cold slots |
|---|---|---|---|---|---|
| warm: held-out likes among rated shows | 0.222 | 0.450 | 0.411 | **0.495** | – |
| cold: ranking only the cold shows | 0.463 (AniList) | can't score | 0.391 | **0.494** | – |
| mixed: everything together | – | 0.346 | – | 0.396 | **0.427** |

- The hybrid beats ALS by 10% on warm shows. The ranker leans mostly on ALS rank and two-tower rank (`feature_gain`
  in the metrics).
- On cold shows the two-tower model alone loses to AniList popularity. Combined with it in the ranker it wins by 7%.
- Cold shows have no list popularity or co-occurrence, so no model ranks them into a top 20 on its own. The served
  ranking reserves positions 5 and 10 (`ranker.cold_slots`) for the best cold shows, which is how the 100 catalogue
  shows absent from the ratings data get recommended at all.

CI runs `python -m kagami.recsys.hybrid check` with the same freshness rules as the ALS gate, the floors in
`evals/hybrid_thresholds.yaml`, and three lifts: hybrid over ALS (warm), hybrid over AniList popularity (cold), and
hybrid with cold slots over ALS (mixed).

The API serves the hybrid model when `data/models/{als,two_tower,ranker}` and `data/features/content` exist, and ALS
alone otherwise. `/recommend` responses say which ranked them (`"model": "hybrid" | "als" | "popularity"`).
`/recommend/similar/{id}` uses ALS for rated shows and two-tower item vectors for unrated ones (`"model": "content"`),
which the show drawer labels "Similar art & story".

## Deployment (AWS)

```
browser ──HTTPS──▶ CloudFront ──▶ S3            static Next.js export (web/out)
                       │
                       └── /search* /recommend* /anime/* /facets /health /events
                           ──▶ ALB (CloudFront only) ──▶ ECS Fargate: FastAPI + SigLIP + recommenders
```

Everything is in `infra/terraform` (eu-north-1, default VPC, no NAT gateway):

- **API image** (`Dockerfile`): code, SigLIP weights and the DVC serving artefacts (catalogue, scene index, ALS,
  two-tower, ranker, content features) baked in, so a task starts without network calls. 1 vCPU / 2 GB.
- **Frontend**: `next build` writes a static export; CloudFront serves it from a private bucket and forwards API
  paths to the ALB, so the browser calls the API on the same HTTPS origin.
- **Canary deploys**: with `alb_enabled = true`, ECS sends 10% of traffic to a new revision, bakes for 5 minutes,
  then shifts the rest. If the 5xx or p95-latency alarm fires during either bake, it shifts traffic back and
  rolls the service back. The ALB only accepts CloudFront's origin ranges plus a secret header.
- **DVC remote**: a versioned S3 bucket. CI pulls the exact artefacts `dvc.lock` pins, which are the ones the
  quality gates checked.
- **CI deploy** (`deploy` job, `main` only, after every gate): pulls the artefacts, builds and pushes the image,
  deploys it to ECS, then syncs the frontend to S3 and invalidates CloudFront. GitHub reaches AWS through OIDC,
  so no AWS keys are stored in GitHub.
- **Online loop**: the API writes events to an S3 bucket once a minute (kept 400 days; Firehose's layout, as
  this account's AWS organization denies Firehose); Feast's online store is an on-demand
  DynamoDB table and its registry sits in the same bucket. All three cost nothing while idle.
- **Cost control**: `desired_count = 0` and `alb_enabled = false` by default. The site loads, but search is
  offline until you turn the API on.

First-time setup:

```bash
cd infra/terraform
cp backend.hcl.example backend.hcl && cp terraform.tfvars.example terraform.tfvars  # fill in the account id
terraform init -backend-config=backend.hcl && terraform apply
(cd ../.. && dvc remote add --local -d s3 "$(cd infra/terraform && terraform output -raw dvc_remote)" && dvc push)
gh variable set DVC_REMOTE --body "$(terraform output -raw dvc_remote)"
gh variable set AWS_DEPLOY_ROLE_ARN --body "$(terraform output -raw github_deploy_role_arn)"
gh variable set WEB_BUCKET --body "$(terraform output -raw web_bucket)"
gh variable set CLOUDFRONT_DISTRIBUTION_ID --body "$(terraform output -raw cloudfront_distribution_id)"
```

Demo, then scale back to zero:

```bash
terraform apply -var alb_enabled=true -var desired_count=1   # site_url output serves search and recommendations
terraform apply                                              # back to $0 compute
```

## Online loop

```
frontend ──▶ /events ──▶ JSONL in data/events (local) │ gzipped JSONL ──▶ S3 events/dt=YYYY-MM-DD/ (AWS)
   │                └──▶ Feast online store: recent clicks/likes per visitor (SQLite │ DynamoDB)
   └──▶ /recommend {visitor_id} ──▶ A/B arm (ALS │ hybrid) + recent clicks as seeds ──▶ exposure event
weekly retrain.yml: export events ─▶ drift check ─▶ A/B report ─▶ dvc repro ─▶ quality gates ─▶ commit + deploy
```

- **Events**: the frontend sends searches, clicks (with the `request_id` of the row they came from) and likes to
  `POST /events`, batched and best-effort. Visitors are anonymous: a random id in localStorage. `/recommend` logs
  each "For you" exposure server-side, so ad blockers can't skew the A/B test. `python -m kagami.events export`
  writes everything to `data/processed/events.parquet` (from S3 when `KAGAMI_EVENTS_S3_URI` is set).
- **A/B test** (`kagami/experiments.py`): visitors are hashed into ALS (control) or hybrid (treatment), 50/50,
  so their arm is sticky without stored state. `python -m kagami.experiments report` compares conversion and
  per-visitor CTR with 95% confidence intervals, checks sample-ratio mismatch, and only calls a winner with 100+
  visitors per arm. `KAGAMI_RECS_EXPERIMENT=""` switches it off.
- **Online features** (`feature_repo/`, `kagami/online.py`): every click or like updates the visitor's row in
  Feast; `/recommend` adds their last 10 clicked shows to their likes, so "For you" changes after they open a
  show. Run `python -m kagami.online apply` once locally (SQLite); on AWS the deploy applies it to DynamoDB.
- **Retraining on events**: the `export_events` and `build_interactions` DVC stages turn visitor likes (rating
  10) and clicks (rating 7, below the eval's like threshold) into extra users alongside the MyAnimeList ratings.
  Stages downstream only rerun when the interactions changed.
- **Drift** (`kagami/drift.py`, Evidently): recent liked/clicked shows against the training data's liked shows
  (format, genre, year, popularity), and this week's searches against last week's (mode, length, results).
- **Scheduled retraining** (`.github/workflows/retrain.yml`, Mondays 04:00 UTC or on demand): retrains, runs
  the same quality gates as CI, and only if the models changed and every gate passes, commits `dvc.lock` and the
  metrics to `main`, pushes the artefacts and deploys through `deploy.yml`.
- **Simulated traffic**: `python -m kagami.simulate --api <url> --visitors 400` replays MyAnimeList users (like 5
  of their shows, click recommendations among their other liked shows); start the local API with
  `KAGAMI_EVENTS_RATE_LIMIT=0 KAGAMI_EVENTS_MAX_VISITORS_PER_IP=0` so `/events` does not rate-limit the replay. Their
  ids start `sim-`, so retraining leaves them out and the A/B report can exclude them (`--simulated exclude`).

## LLM layer

Amazon Bedrock, Nova Micro through the EU cross-region inference profile (`eu.amazon.nova-micro-v1:0`).
Everything works without it: with `KAGAMI_LLM_PROVIDER=off` (the local default) or on any LLM failure, search
runs on the words as typed and explanations come from a template.

- **Query rewrite** (`kagami/rewrite.py`, `GET /search?rewrite=true`, on in the frontend): the LLM describes the
  single most recognisable image from a matching anime (or nothing, if the query already describes one). SigLIP
  embeds both and they are added, the rewrite at half weight, so a bad rewrite can't take over. The rewrite is
  returned and shown under the search box. Prompt v1 (up to 3 generic phrases, equal weight) failed the gate:
  no gain on vague queries and -0.05 precision@10 on M2's visual ones.
- **"Why this?"** (`kagami/explain.py`, `POST /recommend/explain`): a link under each "For you" poster, fetched
  only when clicked. The prompt holds only catalogue facts (titles, genres, tags, synopsis). An answer is used
  only if it names one of the visitor's likes, no other catalogue show, in at most 30 words; otherwise a template
  from shared genres and tags is used.
- **Cost control** (`kagami/llm.py`): answers are cached (5,000 entries), each API process stops calling the LLM
  after `KAGAMI_LLM_DAILY_TOKEN_BUDGET` tokens a day (500k, about $0.03 with Nova Micro), each client IP gets
  `KAGAMI_LLM_REQUESTS_PER_IP_HOUR` uncached calls an hour (120), and calls time out after 4 s with at most one
  retry. `GET /llm/usage` shows today's calls, cache hits, tokens, estimated cost and p95 latency.
- **Gate** (`python -m kagami.llm_eval run` with Bedrock credentials, DVC stage `evaluate_llm`; CI runs `check`
  on the committed `metrics/llm.json`): on the conversational queries in `evals/rewrite_queries.yaml`, rewritten
  search must beat plain search on precision@10 and nDCG@10; on M2's visual queries it may not lose more than
  0.03; at least 90% of explanations must pass the grounding check. Report: `evals/reports/llm.md`.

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
  events.py          /events schema, local, S3 and Firehose sinks, `python -m kagami.events export`
  experiments.py     A/B assignment and `python -m kagami.experiments report`
  online.py          Feast online features per visitor
  drift.py           Evidently drift checks
  simulate.py        replays MyAnimeList users against a running API
  recsys/            ratings ingestion, visitor interactions, ALS, content features, two-tower, LightGBM hybrid, evals + CI gates
tests/               unit tests (no network, no model download; Postgres tests run when KAGAMI_TEST_PG_DSN is set)
dvc.yaml             pipelines: ingest_anilist -> index_scenes -> evaluate;
                     ingest_ratings + export_events -> build_interactions -> train_als / two-tower / ranker -> evals
feature_repo/        Feast definitions (SQLite locally, DynamoDB on AWS)
web/                 Next.js frontend
evals/               search queries, thresholds and baselines for the search and recommender gates
Dockerfile           API image: code + SigLIP + DVC serving artefacts
infra/terraform/     AWS: ECS Fargate, ALB canary, CloudFront + S3 frontend, DVC remote, GitHub OIDC deploy role,
                     S3 events bucket, DynamoDB online store
.github/workflows/   ci.yml (tests + gates), deploy.yml (reusable), retrain.yml (weekly)
```
