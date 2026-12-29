import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="session")
def baseline() -> dict[str, Any]:
    path = Path(__file__).parent / "fixtures" / "retrieval_baseline.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def policy() -> list[dict[str, Any]]:
    path = Path(__file__).parents[1] / "data" / "processed" / "procurement_chunks.json"
    return json.loads(path.read_text(encoding="utf-8"))
