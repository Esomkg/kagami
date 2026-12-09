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
| M1 | Scene indexing + `/search` API (SigLIP embeddings, pgvector) | ⏳ |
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

# Rebuild the dataset (≈2000 most popular non-adult anime from AniList, ~2 minutes at AniList's rate limit)
dvc repro
```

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
tests/               unit tests (AniList responses mocked with respx)
dvc.yaml             data pipeline
```
