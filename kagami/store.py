"""Scene vector stores: an in-memory NumPy store (local dev, tests) and Postgres + pgvector (deployments).

Both return the same ``Hit`` objects so the API does not care which one is configured.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

ANIME_COLUMNS = ["anime_id", "title", "title_romaji", "format", "season_year", "genres", "cover_url", "site_url"]


@dataclass
class SearchFilters:
    genres: list[str] = field(default_factory=list)  # match any
    year_min: int | None = None
    year_max: int | None = None
    formats: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    exclude_scene_ids: list[str] = field(default_factory=list)


@dataclass
class Hit:
    scene_id: str
    score: float
    kind: str
    image_url: str
    video_url: str | None
    position: float | None
    start_s: float | None
    end_s: float | None
    anime: dict

    def to_dict(self) -> dict:
        return asdict(self)


class VectorStore(Protocol):
    name: str

    def count(self) -> int: ...

    def manifest(self) -> dict: ...

    def search(self, query: np.ndarray, k: int, filters: SearchFilters, per_anime: int) -> list[Hit]: ...

    def anime(self, anime_id: int) -> dict | None: ...

    def scenes_for_anime(self, anime_id: int) -> list[dict]: ...

    def facets(self) -> dict: ...

    def embedding(self, scene_id: str) -> np.ndarray | None: ...


def _none(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def collapse_per_anime(rows: list[tuple[float, dict]], k: int, per_anime: int) -> list[tuple[float, dict]]:
    """Keep rows in score order, at most ``per_anime`` per anime, until ``k`` rows are kept."""
    seen: dict[int, int] = {}
    out = []
    for score, row in rows:
        aid = row["anime_id"]
        if per_anime and seen.get(aid, 0) >= per_anime:
            continue
        seen[aid] = seen.get(aid, 0) + 1
        out.append((score, row))
        if len(out) >= k:
            break
    return out


def _hit(score: float, row: dict, anime: dict) -> Hit:
    return Hit(
        scene_id=row["scene_id"],
        score=round(float(score), 4),
        kind=row["kind"],
        image_url=row["image_url"],
        video_url=_none(row.get("video_url")),
        position=_none(row.get("position")),
        start_s=_none(row.get("start_s")),
        end_s=_none(row.get("end_s")),
        anime={c: _none(anime.get(c)) for c in ANIME_COLUMNS},
    )


# --------------------------------------------------------------------------- index artefact


@dataclass
class SceneIndex:
    """The on-disk index artefact produced by ``python -m kagami.index build``."""

    scenes: pd.DataFrame
    embeddings: np.ndarray
    anime: pd.DataFrame
    manifest: dict

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.scenes.to_parquet(path / "scenes.parquet", index=False)
        self.anime.to_parquet(path / "anime.parquet", index=False)
        np.save(path / "embeddings.npy", self.embeddings.astype(np.float32))
        (path / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> SceneIndex:
        return cls(
            scenes=pd.read_parquet(path / "scenes.parquet"),
            embeddings=np.load(path / "embeddings.npy"),
            anime=pd.read_parquet(path / "anime.parquet"),
            manifest=json.loads((path / "manifest.json").read_text()),
        )


# --------------------------------------------------------------------------- numpy


class NumpyStore:
    name = "numpy"

    def __init__(self, index: SceneIndex):
        if len(index.scenes) != len(index.embeddings):
            raise ValueError("scenes and embeddings have different lengths")
        self.scenes = index.scenes.reset_index(drop=True)
        self.embeddings = index.embeddings.astype(np.float32)
        self.anime_df = index.anime.set_index("anime_id", drop=False)
        meta = self.anime_df.loc[self.scenes["anime_id"]].reset_index(drop=True)
        self._year = meta["season_year"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        self._format = meta["format"].fillna("").to_numpy()
        self._genres = [set(g) for g in meta["genres"]]
        self._kind = self.scenes["kind"].to_numpy()
        self._rows = self.scenes.to_dict("records")
        self._manifest = index.manifest

    def count(self) -> int:
        return len(self.scenes)

    def manifest(self) -> dict:
        return self._manifest

    def _mask(self, f: SearchFilters) -> np.ndarray:
        mask = np.ones(len(self.scenes), bool)
        if f.year_min is not None:
            mask &= self._year >= f.year_min
        if f.year_max is not None:
            mask &= self._year <= f.year_max
        if f.formats:
            mask &= np.isin(self._format, f.formats)
        if f.kinds:
            mask &= np.isin(self._kind, f.kinds)
        if f.exclude_scene_ids:
            mask &= ~np.isin(self.scenes["scene_id"].to_numpy(), f.exclude_scene_ids)
        if f.genres:
            wanted = set(f.genres)
            mask &= np.fromiter((bool(g & wanted) for g in self._genres), bool, len(self._genres))
        return mask

    def search(self, query: np.ndarray, k: int, filters: SearchFilters, per_anime: int) -> list[Hit]:
        idx = np.flatnonzero(self._mask(filters))
        if idx.size == 0:
            return []
        scores = self.embeddings[idx] @ query.astype(np.float32)
        order = np.argsort(-scores)
        ranked = [(float(scores[j]), self._rows[idx[j]]) for j in order]
        kept = collapse_per_anime(ranked, k, per_anime)
        return [_hit(s, r, self.anime_df.loc[r["anime_id"]].to_dict()) for s, r in kept]

    def anime(self, anime_id: int) -> dict | None:
        if anime_id not in self.anime_df.index:
            return None
        return {k: _none(v) for k, v in self.anime_df.loc[anime_id].to_dict().items()}

    def scenes_for_anime(self, anime_id: int) -> list[dict]:
        rows = self.scenes[self.scenes["anime_id"] == anime_id]
        return [{k: _none(v) for k, v in r.items()} for r in rows.to_dict("records")]

    def embedding(self, scene_id: str) -> np.ndarray | None:
        pos = np.flatnonzero(self.scenes["scene_id"].to_numpy() == scene_id)
        return self.embeddings[pos[0]] if len(pos) else None

    def facets(self) -> dict:
        shows = self.anime_df[self.anime_df["anime_id"].isin(self.scenes["anime_id"])]
        genres = pd.Series([g for gs in shows["genres"] for g in gs]).value_counts()
        years = shows["season_year"].dropna()
        return {
            "genres": [{"value": g, "count": int(n)} for g, n in genres.items()],
            "formats": sorted(shows["format"].dropna().unique().tolist()),
            "kinds": sorted(self.scenes["kind"].unique().tolist()),
            "year_min": int(years.min()) if len(years) else None,
            "year_max": int(years.max()) if len(years) else None,
        }


# --------------------------------------------------------------------------- pgvector

PG_ANIME_COLUMNS = ANIME_COLUMNS + ["synopsis", "tags", "studios", "average_score", "popularity"]
PG_SCENE_COLUMNS = ["scene_id", "anime_id", "kind", "image_url", "video_url", "position", "start_s", "end_s"]


class PgVectorStore:
    """Postgres + pgvector. HNSW cosine index with iterative scans so metadata filters still return k rows."""

    name = "pgvector"

    def __init__(self, dsn: str, ef_search: int = 100):
        import psycopg
        from pgvector.psycopg import register_vector

        self._psycopg = psycopg
        self._register = register_vector
        self.dsn = dsn
        self.ef_search = ef_search

    def _connect(self):
        conn = self._psycopg.connect(self.dsn, autocommit=True)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._register(conn)
        return conn

    def load(self, index: SceneIndex) -> None:
        dim = index.embeddings.shape[1]
        anime = index.anime.copy()
        for c in PG_ANIME_COLUMNS:
            if c not in anime:
                anime[c] = None
        with self._connect() as conn, conn.transaction():
            conn.execute("DROP TABLE IF EXISTS scenes; DROP TABLE IF EXISTS anime;")
            conn.execute(
                """
                CREATE TABLE anime (
                    anime_id integer PRIMARY KEY, title text NOT NULL, title_romaji text, format text,
                    season_year integer, genres text[] NOT NULL DEFAULT '{}', cover_url text, site_url text,
                    synopsis text, tags text[] NOT NULL DEFAULT '{}', studios text[] NOT NULL DEFAULT '{}',
                    average_score integer, popularity integer
                )"""
            )
            conn.execute(
                f"""
                CREATE TABLE scenes (
                    scene_id text PRIMARY KEY, anime_id integer NOT NULL REFERENCES anime(anime_id),
                    kind text NOT NULL, image_url text NOT NULL, video_url text, position real,
                    start_s real, end_s real, embedding vector({dim}) NOT NULL
                )"""
            )
            with conn.cursor() as cur:
                placeholders = ", ".join(["%s"] * len(PG_ANIME_COLUMNS))
                cur.executemany(
                    f"INSERT INTO anime ({', '.join(PG_ANIME_COLUMNS)}) VALUES ({placeholders})",
                    [[_none(r[c]) for c in PG_ANIME_COLUMNS] for r in anime.to_dict("records")],
                )
                cur.executemany(
                    f"INSERT INTO scenes ({', '.join(PG_SCENE_COLUMNS)}, embedding) "
                    f"VALUES ({', '.join(['%s'] * (len(PG_SCENE_COLUMNS) + 1))})",
                    [
                        [_none(r[c]) for c in PG_SCENE_COLUMNS] + [vec]
                        for r, vec in zip(index.scenes.to_dict("records"), index.embeddings, strict=True)
                    ],
                )
            conn.execute("CREATE INDEX scenes_embedding_hnsw ON scenes USING hnsw (embedding vector_cosine_ops)")
            conn.execute("CREATE INDEX scenes_anime_id ON scenes (anime_id)")
            conn.execute("CREATE INDEX anime_genres ON anime USING gin (genres)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS index_manifest (id int PRIMARY KEY DEFAULT 1, manifest jsonb NOT NULL)"
            )
            conn.execute(
                "INSERT INTO index_manifest (id, manifest) VALUES (1, %s) "
                "ON CONFLICT (id) DO UPDATE SET manifest = EXCLUDED.manifest",
                [json.dumps(index.manifest)],
            )

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT count(*) FROM scenes").fetchone()[0]

    def manifest(self) -> dict:
        with self._connect() as conn:
            row = conn.execute("SELECT manifest FROM index_manifest WHERE id = 1").fetchone()
        return row[0] if row else {}

    def search(self, query: np.ndarray, k: int, filters: SearchFilters, per_anime: int) -> list[Hit]:
        where, params = [], []
        if filters.year_min is not None:
            where.append("a.season_year >= %s")
            params.append(filters.year_min)
        if filters.year_max is not None:
            where.append("a.season_year <= %s")
            params.append(filters.year_max)
        if filters.formats:
            where.append("a.format = ANY(%s)")
            params.append(filters.formats)
        if filters.kinds:
            where.append("s.kind = ANY(%s)")
            params.append(filters.kinds)
        if filters.genres:
            where.append("a.genres && %s")
            params.append(filters.genres)
        if filters.exclude_scene_ids:
            where.append("NOT (s.scene_id = ANY(%s))")
            params.append(filters.exclude_scene_ids)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        # Over-fetch so collapsing to `per_anime` scenes per show still leaves k results; widen the window
        # when one show's shots fill it, until k results survive or the filtered rows run out.
        limit = k * 8 if per_anime else k
        sql = f"""
            SELECT s.scene_id, s.anime_id, s.kind, s.image_url, s.video_url, s.position, s.start_s, s.end_s,
                   {", ".join("a." + c for c in ANIME_COLUMNS if c != "anime_id")},
                   1 - (s.embedding <=> %s) AS score
            FROM scenes s JOIN anime a USING (anime_id)
            {clause}
            ORDER BY s.embedding <=> %s
            LIMIT %s"""
        vec = query.astype(np.float32)
        with self._connect() as conn:
            conn.execute(f"SET hnsw.ef_search = {int(self.ef_search)}")
            conn.execute("SET hnsw.iterative_scan = relaxed_order")
            while True:
                cur = conn.execute(sql, [vec, *params, vec, limit])
                cols = [d.name for d in cur.description]
                rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
                rows.sort(key=lambda r: -r["score"])
                kept = collapse_per_anime([(r["score"], r) for r in rows], k, per_anime)
                if len(kept) >= k or len(rows) < limit:
                    break
                limit *= 4
        return [_hit(s, r, r) for s, r in kept]

    def anime(self, anime_id: int) -> dict | None:
        with self._connect() as conn:
            cur = conn.execute(f"SELECT {', '.join(PG_ANIME_COLUMNS)} FROM anime WHERE anime_id = %s", [anime_id])
            row = cur.fetchone()
        return dict(zip(PG_ANIME_COLUMNS, row, strict=True)) if row else None

    def scenes_for_anime(self, anime_id: int) -> list[dict]:
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT {', '.join(PG_SCENE_COLUMNS)} FROM scenes WHERE anime_id = %s ORDER BY scene_id", [anime_id]
            )
            return [dict(zip(PG_SCENE_COLUMNS, r, strict=True)) for r in cur.fetchall()]

    def embedding(self, scene_id: str) -> np.ndarray | None:
        with self._connect() as conn:
            row = conn.execute("SELECT embedding FROM scenes WHERE scene_id = %s", [scene_id]).fetchone()
        if row is None:
            return None
        vec = row[0]  # pgvector >= 0.4 decodes to Vector, older releases to ndarray
        return np.asarray(vec.to_numpy() if hasattr(vec, "to_numpy") else vec, dtype=np.float32)

    def facets(self) -> dict:
        with self._connect() as conn:
            genres = conn.execute(
                "SELECT g, count(*) FROM anime a, unnest(a.genres) g"
                " WHERE EXISTS (SELECT 1 FROM scenes s WHERE s.anime_id = a.anime_id)"
                " GROUP BY g ORDER BY count(*) DESC, g"
            ).fetchall()
            formats = conn.execute(
                "SELECT DISTINCT format FROM anime a WHERE format IS NOT NULL"
                " AND EXISTS (SELECT 1 FROM scenes s WHERE s.anime_id = a.anime_id) ORDER BY format"
            ).fetchall()
            kinds = conn.execute("SELECT DISTINCT kind FROM scenes ORDER BY kind").fetchall()
            years = conn.execute(
                "SELECT min(season_year), max(season_year) FROM anime a"
                " WHERE EXISTS (SELECT 1 FROM scenes s WHERE s.anime_id = a.anime_id)"
            ).fetchone()
        return {
            "genres": [{"value": g, "count": int(n)} for g, n in genres],
            "formats": [f for (f,) in formats],
            "kinds": [k for (k,) in kinds],
            "year_min": years[0],
            "year_max": years[1],
        }
