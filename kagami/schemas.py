"""Pandera data contracts. Pipelines validate their outputs against these before writing them."""

import pandera.pandas as pa
from pandera.typing import Series

FORMATS = ["TV", "TV_SHORT", "MOVIE", "SPECIAL", "OVA", "ONA", "MUSIC"]
URL_RE = r"^https://"


class AnimeSchema(pa.DataFrameModel):
    anime_id: Series[int] = pa.Field(unique=True, gt=0)
    mal_id: Series[pa.Int64] = pa.Field(nullable=True, gt=0)
    title: Series[str] = pa.Field(str_length={"min_value": 1})
    title_romaji: Series[str] = pa.Field(nullable=True)
    title_native: Series[str] = pa.Field(nullable=True)
    synopsis: Series[str]
    format: Series[str] = pa.Field(nullable=True, isin=FORMATS)
    status: Series[str] = pa.Field(nullable=True)
    episodes: Series[pa.Int64] = pa.Field(nullable=True, ge=0)
    duration_min: Series[pa.Int64] = pa.Field(nullable=True, ge=0)
    season: Series[str] = pa.Field(nullable=True, isin=["WINTER", "SPRING", "SUMMER", "FALL"])
    season_year: Series[pa.Int64] = pa.Field(nullable=True, ge=1900, le=2100)
    genres: Series[object]
    tags: Series[object]
    average_score: Series[pa.Int64] = pa.Field(nullable=True, ge=0, le=100)
    popularity: Series[int] = pa.Field(ge=0)
    favourites: Series[int] = pa.Field(ge=0)
    cover_url: Series[str] = pa.Field(nullable=True, str_matches=URL_RE)
    cover_color: Series[str] = pa.Field(nullable=True, str_matches=r"^#[0-9a-fA-F]{6}$")
    banner_url: Series[str] = pa.Field(nullable=True, str_matches=URL_RE)
    trailer_site: Series[str] = pa.Field(nullable=True)
    trailer_id: Series[str] = pa.Field(nullable=True, str_matches=r"^[A-Za-z0-9_-]+$")
    studios: Series[object]
    site_url: Series[str] = pa.Field(nullable=True, str_matches=URL_RE)

    @pa.dataframe_check
    def lists_are_lists(cls, df):  # noqa: N805
        cols = df[["genres", "tags", "studios"]]
        return cols.map(lambda v: isinstance(v, list | tuple) or hasattr(v, "tolist")).all(axis=1)

    @pa.dataframe_check
    def most_have_synopsis(cls, df):  # noqa: N805
        return (df["synopsis"].str.len() > 0).mean() >= 0.9

    @pa.dataframe_check
    def most_have_cover(cls, df):  # noqa: N805
        return df["cover_url"].notna().mean() >= 0.95

    class Config:
        strict = True
        coerce = False


class RatingSchema(pa.DataFrameModel):
    """One MyAnimeList list entry per (user, show), joined to AniList ids. rating 0 = on the list but unscored."""

    user_id: Series[int] = pa.Field(gt=0)
    anime_id: Series[int] = pa.Field(gt=0)
    rating: Series[int] = pa.Field(ge=0, le=10)

    @pa.dataframe_check
    def one_rating_per_user_and_show(cls, df):  # noqa: N805
        return ~df.duplicated(["user_id", "anime_id"])

    class Config:
        strict = True
        coerce = False
