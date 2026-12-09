"""Flatten raw AniList media records into the `anime` table."""

from __future__ import annotations

import html
import re

import pandas as pd

from kagami.config import settings

_TAG_RE = re.compile(r"<[^>]+>")
_SOURCE_RE = re.compile(r"\s*\((?:Source|Written by)[^)]*\)\s*$", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]+")


def clean_synopsis(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = html.unescape(_TAG_RE.sub("", text)).replace("\r", "")
    text = _SOURCE_RE.sub("", text.strip())
    lines = [_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def to_row(media: dict, min_tag_rank: int = settings.min_tag_rank) -> dict:
    title = media.get("title") or {}
    trailer = media.get("trailer") or {}
    cover = media.get("coverImage") or {}
    studios = (media.get("studios") or {}).get("nodes") or []
    tags = [t["name"] for t in media.get("tags") or [] if t.get("rank", 0) >= min_tag_rank and not t.get("isAdult")]
    return {
        "anime_id": media["id"],
        "mal_id": media.get("idMal"),
        "title": title.get("english") or title.get("romaji"),
        "title_romaji": title.get("romaji"),
        "title_native": title.get("native"),
        "synopsis": clean_synopsis(media.get("description")),
        "format": media.get("format"),
        "status": media.get("status"),
        "episodes": media.get("episodes"),
        "duration_min": media.get("duration"),
        "season": media.get("season"),
        "season_year": media.get("seasonYear"),
        "genres": list(media.get("genres") or []),
        "tags": tags,
        "average_score": media.get("averageScore"),
        "popularity": media.get("popularity") or 0,
        "favourites": media.get("favourites") or 0,
        "cover_url": cover.get("extraLarge") or cover.get("large"),
        "cover_color": cover.get("color"),
        "banner_url": media.get("bannerImage"),
        "trailer_site": trailer.get("site"),
        "trailer_id": (trailer.get("id") or "").strip() or None,
        "studios": [s["name"] for s in studios],
        "site_url": media.get("siteUrl"),
    }


NULLABLE_INT_COLS = ["mal_id", "episodes", "duration_min", "season_year", "average_score"]


def to_frame(records: list[dict], min_tag_rank: int = settings.min_tag_rank) -> pd.DataFrame:
    df = pd.DataFrame([to_row(m, min_tag_rank) for m in records])
    df = df.drop_duplicates("anime_id", keep="first").reset_index(drop=True)
    for col in NULLABLE_INT_COLS:
        df[col] = df[col].astype("Int64")
    df["anime_id"] = df["anime_id"].astype("int64")
    df["popularity"] = df["popularity"].astype("int64")
    df["favourites"] = df["favourites"].astype("int64")
    return df
