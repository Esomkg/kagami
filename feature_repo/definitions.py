"""Feast definitions for Kagami's online features: what each visitor did recently.

The API pushes a visitor's row whenever /events receives a click or like, and reads it in /recommend, so
recommendations react to clicks within the same visit. The file source is the batch backfill that
`python -m kagami.online materialize` builds from data/processed/events.parquet.
"""

import os
from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, PushSource, ValueType
from feast.types import Array, Int64

visitor = Entity(name="visitor", join_keys=["visitor_id"], value_type=ValueType.STRING)

activity_file = FileSource(
    name="visitor_activity_file",
    path=os.environ.get(
        "KAGAMI_FEAST_SOURCE", str(Path(__file__).resolve().parent.parent / "data/processed/visitor_activity.parquet")
    ),
    timestamp_field="event_timestamp",
)

activity_push = PushSource(name="visitor_activity_push", batch_source=activity_file)

visitor_activity = FeatureView(
    name="visitor_activity",
    entities=[visitor],
    ttl=timedelta(days=30),
    schema=[
        Field(name="recent_clicks", dtype=Array(Int64)),
        Field(name="recent_likes", dtype=Array(Int64)),
        Field(name="clicks", dtype=Int64),
        Field(name="searches", dtype=Int64),
    ],
    source=activity_push,
    online=True,
)
