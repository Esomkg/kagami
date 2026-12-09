"""Visitor events: what the frontend and /recommend log, where they are stored, and the export the pipeline reads.

Events are written as JSON lines, locally under data/events/dt=YYYY-MM-DD/ or, on AWS, through a Firehose delivery
stream that buffers them into S3 with the same layout. `python -m kagami.events export` turns either into
data/processed/events.parquet, the input of the retraining, A/B and drift jobs.
"""

from __future__ import annotations

import argparse
import atexit
import gzip
import json
import logging
import os
import socket
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, Field

from kagami.config import settings

log = logging.getLogger("kagami.events")

VISITOR_ID = r"^[A-Za-z0-9_-]{8,64}$"


class ClientEvent(BaseModel):
    """One thing a visitor did. `request_id` ties a click on a recommendation to the /recommend call that showed it."""

    type: Literal["search", "click", "like", "unlike"]
    surface: Literal["search", "for_you", "drawer"] | None = None
    anime_id: Annotated[int, Field(gt=0, lt=2**31)] | None = None
    position: Annotated[int, Field(ge=0, le=500)] | None = None
    query: Annotated[str, Field(max_length=300)] | None = None
    mode: Literal["text", "image", "similar"] | None = None
    results: Annotated[int, Field(ge=0, le=500)] | None = None
    request_id: Annotated[str, Field(max_length=64)] | None = None


class EventBatch(BaseModel):
    visitor_id: Annotated[str, Field(pattern=VISITOR_ID)]
    events: list[ClientEvent] = Field(min_length=1, max_length=50)


# Every stored record has exactly these fields, so the export has a fixed schema however old the files are.
COLUMNS = {
    "ts": "datetime64[ns, UTC]",
    "visitor_id": "string",
    "type": "string",  # search | click | like | unlike | recommend (server-side exposure)
    "surface": "string",
    "anime_id": "Int64",
    "anime_ids": "object",  # recommend: the shows shown, in order
    "position": "Int64",
    "query": "string",
    "mode": "string",
    "results": "Int64",
    "request_id": "string",
    "experiment": "string",
    "variant": "string",
    "model": "string",
}


def record(visitor_id: str, event: dict, experiment: str | None = None, variant: str | None = None) -> dict:
    out = {k: None for k in COLUMNS}
    out.update({k: v for k, v in event.items() if k in COLUMNS})
    out.update(ts=datetime.now(timezone.utc).isoformat(), visitor_id=visitor_id, experiment=experiment, variant=variant)
    return out


class EventSink(Protocol):
    name: str

    def write(self, records: list[dict]) -> None: ...


class NullSink:
    name = "off"

    def write(self, records: list[dict]) -> None:
        pass


class LocalSink:
    """Appends JSON lines to <dir>/dt=YYYY-MM-DD/<host>-<pid>.jsonl, the layout Firehose writes to S3."""

    name = "local"

    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = threading.Lock()
        self.part = f"{socket.gethostname()}-{os.getpid()}.jsonl"

    def write(self, records: list[dict]) -> None:
        if not records:
            return
        path = self.directory / f"dt={records[0]['ts'][:10]}" / self.part
        lines = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                f.write(lines)


class FirehoseSink:
    """Sends records to a Kinesis Data Firehose stream, which batches them into gzipped JSON-lines files in S3."""

    name = "firehose"

    def __init__(self, stream: str, client=None):
        if client is None:
            import boto3

            client = boto3.client("firehose", region_name=settings.aws_region)
        self.stream, self.client = stream, client

    def write(self, records: list[dict]) -> None:
        pending = [{"Data": (json.dumps(r, separators=(",", ":")) + "\n").encode()} for r in records]
        for _ in range(3):  # PutRecordBatch can partially fail under throttling; resend only the failed records
            if not pending:
                return
            resp = self.client.put_record_batch(DeliveryStreamName=self.stream, Records=pending)
            if not resp.get("FailedPutCount"):
                return
            pending = [rec for rec, res in zip(pending, resp["RequestResponses"], strict=True) if "ErrorCode" in res]
        log.warning("dropped %d events after retries", len(pending))


class S3Sink:
    """Buffers records and writes them as gzipped JSON-lines objects under <prefix>dt=YYYY-MM-DD/, the layout
    Firehose uses, every `flush_s` seconds or `max_records` records. For accounts where Firehose isn't allowed.
    A crashed process loses at most its unflushed buffer; a normal shutdown flushes it."""

    name = "s3"

    def __init__(self, uri: str, client=None, flush_s: float = 60.0, max_records: int = 1000, start: bool = True):
        if not uri.startswith("s3://"):
            raise ValueError(f"S3 sink needs an s3:// URI, got {uri!r}")
        self.bucket, _, prefix = uri[5:].partition("/")
        self.prefix = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        if client is None:
            import boto3
            from botocore.config import Config

            # Bounded timeouts/retries so a graceful shutdown flush finishes within ECS's stop timeout.
            cfg = Config(connect_timeout=5, read_timeout=10, retries={"max_attempts": 2})
            client = boto3.client("s3", region_name=settings.aws_region, config=cfg)
        self.client, self.flush_s, self.max_records = client, flush_s, max_records
        self.buffer: list[dict] = []
        self.lock = threading.Lock()
        self.host = f"{socket.gethostname()}-{os.getpid()}"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._loop, name="kagami-events-s3", daemon=True)
            self._thread.start()
            atexit.register(self.close)

    def write(self, records: list[dict]) -> None:
        with self.lock:
            self.buffer.extend(records)
            full = len(self.buffer) >= self.max_records
        if full:
            self.flush()

    def flush(self) -> None:
        with self.lock:
            records, self.buffer = self.buffer, []
        by_day: dict[str, list[dict]] = {}
        for r in records:
            by_day.setdefault(r["ts"][:10], []).append(r)
        for day, rows in by_day.items():
            body = gzip.compress("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode())
            key = f"{self.prefix}dt={day}/{self.host}-{uuid.uuid4().hex[:12]}.jsonl.gz"
            try:
                self.client.put_object(Bucket=self.bucket, Key=key, Body=body, ContentEncoding="gzip")
            except Exception as err:  # noqa: BLE001 - never fail a request over analytics
                log.warning("dropped %d events: %s", len(rows), err)

    def close(self, timeout: float = 20.0) -> None:
        """Stop the periodic flusher, wait for any in-flight upload, then flush remaining buffered events."""
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self.flush()

    def _loop(self) -> None:
        while not self._stop.wait(self.flush_s):
            self.flush()


def default_sink() -> EventSink:
    if settings.events_sink == "s3":
        if not settings.events_s3_uri:
            raise ValueError("KAGAMI_EVENTS_SINK=s3 needs KAGAMI_EVENTS_S3_URI")
        return S3Sink(settings.events_s3_uri)
    if settings.events_sink == "firehose":
        if not settings.events_stream:
            raise ValueError("KAGAMI_EVENTS_SINK=firehose needs KAGAMI_EVENTS_STREAM")
        return FirehoseSink(settings.events_stream)
    if settings.events_sink == "local":
        return LocalSink(settings.events_dir)
    return NullSink()


def _lines_local(directory: Path):
    for path in sorted(directory.glob("dt=*/*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            yield from f


def _lines_s3(uri: str):
    import boto3

    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3", region_name=settings.aws_region)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if "/errors/" in obj["Key"]:
                continue
            body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
            if obj["Key"].endswith(".gz") or body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
            yield from body.decode().splitlines()


def to_frame(lines) -> pd.DataFrame:
    rows = []
    for line in lines:
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping a malformed event line")
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    df["anime_ids"] = df["anime_ids"].map(lambda v: list(v) if isinstance(v, list) else [])
    df = df.astype({k: v for k, v in COLUMNS.items() if k not in ("ts", "anime_ids")})
    return df.sort_values(["ts", "visitor_id"], kind="stable", ignore_index=True)


def export(out: Path, source: str | None = None) -> pd.DataFrame:
    """All events, from S3 when `source` (or KAGAMI_EVENTS_S3_URI) is an s3:// URI, else from the local event dir."""
    source = source if source is not None else settings.events_s3_uri
    lines = _lines_s3(source) if source.startswith("s3://") else _lines_local(Path(source or settings.events_dir))
    df = to_frame(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("exported %d events from %d visitors to %s", len(df), df["visitor_id"].nunique(), out)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write data/processed/events.parquet")
    e.add_argument("--source", default=None, help="s3://bucket/prefix/ or a local dir (default: settings)")
    e.add_argument("--out", type=Path, default=settings.processed_dir / "events.parquet")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    export(args.out, args.source)


if __name__ == "__main__":
    main()
