import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def anilist_page() -> dict:
    return json.loads((FIXTURES / "anilist_page.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _no_side_effects(monkeypatch):
    """Tests don't write events to data/events or use the developer's local feature store unless they opt in."""
    from kagami.config import settings

    monkeypatch.setattr(settings, "events_sink", "off")
    monkeypatch.setattr(settings, "online_features", False)
