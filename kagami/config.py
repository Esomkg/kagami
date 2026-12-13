from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KAGAMI_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    anilist_url: str = "https://graphql.anilist.co"
    anilist_page_size: int = 50
    # AniList allows 90 requests/minute normally and 30/minute when degraded; stay under the lower limit.
    anilist_min_interval_s: float = 2.1
    min_tag_rank: int = 60

    embed_model: str = "google/siglip-base-patch16-224"
    embed_batch_size: int = 32
    # Wraps free-text queries before they are embedded; "{q}" is replaced by the query.
    text_query_template: str = "{q}"
    store: str = "numpy"  # numpy | pgvector
    pg_dsn: str = "postgresql://kagami:kagami@localhost:5432/kagami"
    cors_origins: list[str] = ["http://localhost:3000"]
    max_upload_mb: int = 10
    max_upload_pixels: int = 40_000_000
    # experiment tracking for offline evals and tuning (MLflow is optional: pip install -r requirements-ml.txt)
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    aws_region: str = "eu-north-1"
    # where /events writes: local (JSONL under data/events) | s3 (gzipped JSONL, once a minute) | firehose | off
    events_sink: str = "local"
    events_stream: str = ""  # Firehose delivery stream name when events_sink=firehose
    events_s3_uri: str = ""  # s3://bucket/prefix/ for the s3 sink; `kagami.events export` reads it when set
    # rate limiting on public /events to curb forged visitor identities entering retraining
    trusted_proxies: int = 0  # hops in front of the API (2 behind CloudFront + ALB) for client IP extraction
    events_rate_limit: int = 60  # max /events requests per client IP per minute (0 disables)
    events_max_visitors_per_ip: int = 20  # max distinct visitor_ids per client IP per hour (0 disables)
    # A/B test of the "For you" recommender: visitors are hashed into control (ALS) or treatment (hybrid)
    recs_experiment: str = "recs-hybrid-vs-als"  # "" switches the experiment off: everyone gets the served model
    recs_treatment_share: float = 0.5
    # Feast online features (each visitor's recent clicks); off when the feature repo has not been applied
    online_features: bool = True
    feast_repo: Path = Path("feature_repo")
    feast_yaml: str = "feature_store.yaml"
    # M8 LLM layer: query rewriting and "why this?" explanations. off | bedrock | fake
    llm_provider: str = "off"
    llm_model_id: str = "eu.amazon.nova-micro-v1:0"  # EU cross-region inference profile
    llm_timeout_s: float = 4.0
    llm_daily_token_budget: int = 500_000  # per API process, input + output; 0 = unlimited
    llm_requests_per_ip_hour: int = 120  # uncached LLM calls per client IP
    llm_cache_size: int = 5000
    llm_usd_per_m_input: float = 0.035  # Nova Micro on-demand price, for the cost estimate in /llm/usage
    llm_usd_per_m_output: float = 0.14
    rewrite_max_queries: int = 1
    rewrite_weight: float = 0.5  # rewrite vs typed query in the fused embedding (0.25-0.75 all pass the gate)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def image_cache_dir(self) -> Path:
        return self.data_dir / "cache" / "images"

    @property
    def thumb_dir(self) -> Path:
        return self.data_dir / "thumbnails"

    @property
    def recs_model_dir(self) -> Path:
        return self.data_dir / "models" / "als"

    @property
    def content_dir(self) -> Path:
        return self.data_dir / "features" / "content"

    @property
    def events_dir(self) -> Path:
        return self.data_dir / "events"

    @property
    def hybrid_model_dir(self) -> Path:
        return self.data_dir / "models" / "hybrid"


settings = Settings()
