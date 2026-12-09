import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def anilist_page() -> dict:
    return json.loads((FIXTURES / "anilist_page.json").read_text(encoding="utf-8"))
