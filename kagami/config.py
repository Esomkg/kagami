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
    def hybrid_model_dir(self) -> Path:
        return self.data_dir / "models" / "hybrid"


settings = Settings()
