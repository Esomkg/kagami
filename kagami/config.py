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

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


settings = Settings()
