"""Feast online features per visitor: recent clicks and likes, counts. Updated from /events, read by /recommend.

python -m kagami.online apply         # register the feature view (creates the SQLite DB or DynamoDB table)
python -m kagami.online materialize   # backfill visitors with no row yet from data/processed/events.parquet
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from kagami.config import settings

log = logging.getLogger("kagami.online")

FEATURES = ["recent_clicks", "recent_likes", "clicks", "searches"]
VIEW, PUSH = "visitor_activity", "visitor_activity_push"
RECENT = 20  # shows kept per list, newest first


@dataclass
class Activity:
    recent_clicks: list[int] = field(default_factory=list)
    recent_likes: list[int] = field(default_factory=list)
    clicks: int = 0
    searches: int = 0

    def apply(self, event: dict) -> None:
        kind, anime = event.get("type"), event.get("anime_id")
        if kind == "search":
            self.searches += 1
        elif kind == "click" and anime:
            self.clicks += 1
            self.recent_clicks = [anime, *(a for a in self.recent_clicks if a != anime)][:RECENT]
        elif kind == "like" and anime:
            self.recent_likes = [anime, *(a for a in self.recent_likes if a != anime)][:RECENT]
        elif kind == "unlike" and anime:
            self.recent_likes = [a for a in self.recent_likes if a != anime]


def _definitions(repo: Path):
    spec = importlib.util.spec_from_file_location("kagami_feature_repo", repo / "definitions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OnlineFeatures:
    def __init__(self, repo: Path, yaml: str):
        from feast import FeatureStore

        self.repo = repo.resolve()
        self.store = FeatureStore(repo_path=str(self.repo), fs_yaml_file=self.repo / yaml)
        self.lock = threading.Lock()  # read-modify-write per visitor, and SQLite connections aren't thread-safe

    def apply(self) -> None:
        for path in (self.store.config.registry.path, getattr(self.store.config.online_store, "path", None)):
            if path and "://" not in path:
                Path(self.repo, path).parent.mkdir(parents=True, exist_ok=True)
        d = _definitions(self.repo)
        self.store.apply([d.visitor, d.activity_file, d.activity_push, d.visitor_activity])

    def is_ready(self) -> bool:
        try:
            self.store.get_feature_view(VIEW)
            return True
        except Exception:  # noqa: BLE001 - missing registry, view or backend all mean "not applied"
            return False

    def get_many(self, visitor_ids: list[str]) -> dict[str, Activity]:
        rows = [{"visitor_id": v} for v in visitor_ids]
        resp = self.store.get_online_features([f"{VIEW}:{f}" for f in FEATURES], rows).to_dict()
        out = {}
        for i, v in enumerate(visitor_ids):
            values = {f: resp[f][i] for f in FEATURES}
            if any(x is not None for x in values.values()):
                out[v] = Activity(
                    recent_clicks=list(values["recent_clicks"] or []),
                    recent_likes=list(values["recent_likes"] or []),
                    clicks=int(values["clicks"] or 0),
                    searches=int(values["searches"] or 0),
                )
        return out

    def get(self, visitor_id: str) -> Activity | None:
        with self.lock:
            return self.get_many([visitor_id]).get(visitor_id)

    def push(self, activities: dict[str, Activity]) -> None:
        now = datetime.now(timezone.utc)
        df = pd.DataFrame(
            [{"visitor_id": v, "event_timestamp": now, **a.__dict__} for v, a in activities.items()],
        )
        self.store.push(PUSH, df)

    def update(self, visitor_id: str, events: list[dict]) -> Activity:
        with self.lock:
            activity = self.get_many([visitor_id]).get(visitor_id, Activity())
            for e in events:
                activity.apply(e)
            self.push({visitor_id: activity})
            return activity


def activities(events: pd.DataFrame) -> dict[str, Activity]:
    out: dict[str, Activity] = {}
    for row in events[events["type"].isin(["search", "click", "like", "unlike"])].itertuples(index=False):
        anime = None if pd.isna(row.anime_id) else int(row.anime_id)
        out.setdefault(row.visitor_id, Activity()).apply({"type": row.type, "anime_id": anime})
    return out


def build_frame(events: pd.DataFrame) -> pd.DataFrame:
    last = events.groupby("visitor_id")["ts"].max()
    rows = [{"visitor_id": v, "event_timestamp": last[v], **a.__dict__} for v, a in activities(events).items()]
    return pd.DataFrame(rows, columns=["visitor_id", "event_timestamp", *FEATURES])


def materialize(store: OnlineFeatures, events: pd.DataFrame, chunk: int = 500) -> int:
    """Push activity for visitors the online store has no row for. Live rows are newer than any export: kept."""
    acts = list(activities(events).items())
    pushed = 0
    for start in range(0, len(acts), chunk):
        part = dict(acts[start : start + chunk])
        with store.lock:
            live = store.get_many(list(part))
            missing = {v: a for v, a in part.items() if v not in live}
            if missing:
                store.push(missing)
        pushed += len(missing)
    return pushed


_default: OnlineFeatures | None = None
_default_lock = threading.Lock()
_retry_at = 0.0
RETRY_S = 300


def default_online() -> OnlineFeatures | None:
    """The configured feature store, or None when online features are off or the repo hasn't been applied."""
    global _default, _retry_at
    if not settings.online_features:
        return None
    with _default_lock:
        if _default is None and time.monotonic() >= _retry_at:
            _retry_at = time.monotonic() + RETRY_S  # checking costs a registry read: not on every request
            try:
                store = OnlineFeatures(settings.feast_repo, settings.feast_yaml)
                if store.is_ready():
                    _default = store
                else:
                    log.warning("online features off for now: run `python -m kagami.online apply`")
            except Exception as err:  # noqa: BLE001
                log.warning("online features off for now: %s", err)
    return _default


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("apply")
    m = sub.add_parser("materialize")
    m.add_argument("--events", type=Path, default=settings.processed_dir / "events.parquet")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    store = OnlineFeatures(settings.feast_repo, settings.feast_yaml)
    if args.cmd == "apply":
        store.apply()
        log.info("applied %s from %s", VIEW, settings.feast_repo / settings.feast_yaml)
        return
    pushed = materialize(store, pd.read_parquet(args.events))
    log.info("backfilled %d visitors' activity into the online store", pushed)


if __name__ == "__main__":
    main()
