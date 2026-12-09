"""AniList GraphQL client for anime metadata."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from kagami.config import settings

log = logging.getLogger(__name__)

MEDIA_QUERY = """
query ($page: Int!, $perPage: Int!) {
  Page(page: $page, perPage: $perPage) {
    pageInfo { hasNextPage currentPage }
    media(type: ANIME, isAdult: false, sort: POPULARITY_DESC) {
      id
      idMal
      title { romaji english native }
      description(asHtml: false)
      format
      status
      episodes
      duration
      season
      seasonYear
      genres
      tags { name rank isAdult }
      averageScore
      popularity
      favourites
      coverImage { extraLarge large color }
      bannerImage
      trailer { id site thumbnail }
      studios(isMain: true) { nodes { name } }
      siteUrl
    }
  }
}
"""


class RateLimited(Exception):
    def __init__(self, retry_after: float):
        super().__init__(f"rate limited, retry after {retry_after}s")
        self.retry_after = retry_after


class AniListClient:
    def __init__(
        self,
        client: httpx.Client | None = None,
        url: str = settings.anilist_url,
        min_interval_s: float = settings.anilist_min_interval_s,
    ):
        self._client = client or httpx.Client(timeout=30)
        self._url = url
        self._min_interval_s = min_interval_s
        self._last_request = 0.0

    def _throttle(self) -> None:
        wait = self._min_interval_s - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    @retry(
        retry=retry_if_exception_type((RateLimited, httpx.TransportError, httpx.HTTPStatusError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, max=60),
        reraise=True,
    )
    def _post(self, query: str, variables: dict) -> dict:
        self._throttle()
        resp = self._client.post(self._url, json={"query": query, "variables": variables})
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", 60))
            log.warning("AniList rate limit hit, sleeping %.0fs", retry_after)
            time.sleep(retry_after)
            raise RateLimited(retry_after)
        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise ValueError(f"AniList error: {body['errors']}")
        return body["data"]

    def iter_popular_anime(self, limit: int, page_size: int = settings.anilist_page_size) -> Iterator[dict]:
        """Yield raw AniList media records, most popular first, skipping adult titles."""
        page, yielded = 1, 0
        while yielded < limit:
            # Keep perPage constant: AniList computes the offset as (page - 1) * perPage.
            data = self._post(MEDIA_QUERY, {"page": page, "perPage": page_size})
            media = data["Page"]["media"]
            for item in media:
                yield item
                yielded += 1
                if yielded >= limit:
                    return
            if not data["Page"]["pageInfo"]["hasNextPage"] or not media:
                return
            page += 1
            log.info("fetched %d anime", yielded)
