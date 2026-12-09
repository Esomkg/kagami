import copy
import json

import httpx
import pandas as pd
import pandera.errors
import pytest
import respx

from kagami.config import settings
from kagami.ingest import __main__ as ingest_cli
from kagami.ingest.anilist import AniListClient
from kagami.ingest.transform import clean_synopsis, to_frame
from kagami.schemas import AnimeSchema

URL = settings.anilist_url


def _page(base: dict, media: list[dict], has_next: bool) -> dict:
    page = copy.deepcopy(base)
    page["data"]["Page"]["media"] = media
    page["data"]["Page"]["pageInfo"]["hasNextPage"] = has_next
    return page


def _client() -> AniListClient:
    return AniListClient(client=httpx.Client(), min_interval_s=0)


def test_clean_synopsis_strips_html_and_source():
    raw = "Eren &amp; Mikasa<br><br>\r\nThe <i>walls</i> fall.<br>\n(Source: MangaHelpers)"
    assert clean_synopsis(raw) == "Eren & Mikasa\n\nThe walls fall."
    assert clean_synopsis(None) == ""


@respx.mock
def test_paginates_until_limit(anilist_page):
    media = anilist_page["data"]["Page"]["media"]
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(200, json=_page(anilist_page, media[:2], True)),
            httpx.Response(200, json=_page(anilist_page, media[2:], True)),
        ]
    )
    out = list(_client().iter_popular_anime(limit=3, page_size=2))
    assert [m["id"] for m in out] == [m["id"] for m in media]
    assert route.call_count == 2
    second = json.loads(route.calls[1].request.content)["variables"]
    assert second == {"page": 2, "perPage": 2}  # same perPage on the last page, so the offset stays aligned


@respx.mock
def test_stops_when_no_next_page(anilist_page):
    media = anilist_page["data"]["Page"]["media"]
    respx.post(URL).mock(return_value=httpx.Response(200, json=_page(anilist_page, media, False)))
    assert len(list(_client().iter_popular_anime(limit=100))) == len(media)


@respx.mock
def test_retries_after_rate_limit(anilist_page, monkeypatch):
    monkeypatch.setattr("kagami.ingest.anilist.time.sleep", lambda s: None)
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "1"}),
            httpx.Response(200, json=_page(anilist_page, anilist_page["data"]["Page"]["media"], False)),
        ]
    )
    assert len(list(_client().iter_popular_anime(limit=3))) == 3
    assert route.call_count == 2


def test_real_records_pass_schema(anilist_page):
    df = to_frame(anilist_page["data"]["Page"]["media"])
    validated = AnimeSchema.validate(df, lazy=True)
    assert validated["anime_id"].is_unique
    assert all(isinstance(g, list) for g in validated["genres"])


def test_schema_rejects_bad_rows(anilist_page):
    df = to_frame(anilist_page["data"]["Page"]["media"])
    bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    bad.loc[1, "average_score"] = 150
    bad.loc[2, "cover_url"] = "http://insecure.example/x.jpg"
    with pytest.raises(pandera.errors.SchemaErrors) as exc:
        AnimeSchema.validate(bad, lazy=True)
    failed = set(exc.value.failure_cases["column"].dropna())
    assert {"anime_id", "average_score", "cover_url"} <= failed


def test_trailer_id_whitespace_is_stripped(anilist_page):
    media = copy.deepcopy(anilist_page["data"]["Page"]["media"])
    media[0]["trailer"] = {"id": "LHtdKWJdif4\t", "site": "youtube", "thumbnail": None}
    df = AnimeSchema.validate(to_frame(media))
    assert df.loc[0, "trailer_id"] == "LHtdKWJdif4"


def test_duplicates_are_dropped(anilist_page):
    media = anilist_page["data"]["Page"]["media"]
    assert len(to_frame(media + media[:1])) == len(media)


@respx.mock
def test_cli_writes_validated_parquet(anilist_page, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    respx.post(URL).mock(return_value=httpx.Response(200, json=anilist_page))
    ingest_cli.run(limit=3, client=_client())
    df = pd.read_parquet(tmp_path / "processed" / "anime.parquet")
    assert len(df) == 3
    assert (tmp_path / "raw" / "anilist_anime.jsonl").read_text().count("\n") == 3
    AnimeSchema.validate(df)


@respx.mock
def test_cli_keeps_previous_snapshot_when_validation_fails(anilist_page, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    raw = tmp_path / "raw" / "anilist_anime.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_text("previous snapshot\n")
    bad = copy.deepcopy(anilist_page)
    for m in bad["data"]["Page"]["media"]:
        m["averageScore"] = 150
    respx.post(URL).mock(return_value=httpx.Response(200, json=bad))
    with pytest.raises(pandera.errors.SchemaErrors):
        ingest_cli.run(limit=3, client=_client())
    assert raw.read_text() == "previous snapshot\n"
    assert not (tmp_path / "processed" / "anime.parquet").exists()


def test_min_tag_rank_controls_tags(anilist_page):
    media = anilist_page["data"]["Page"]["media"]
    strict, loose = to_frame(media, min_tag_rank=95), to_frame(media, min_tag_rank=0)
    assert sum(map(len, strict["tags"])) < sum(map(len, loose["tags"]))
