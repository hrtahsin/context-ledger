import json
import os
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def isolate_openai_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep developer credentials out of tests, including local DB regressions."""
    for name in tuple(os.environ):
        if name.startswith("OPENAI_"):
            monkeypatch.delenv(name)


@pytest.fixture(scope="session")
def baseline() -> dict[str, Any]:
    path = Path(__file__).parent / "fixtures" / "retrieval_baseline.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def policy() -> list[dict[str, Any]]:
    path = Path(__file__).parents[1] / "data" / "processed" / "procurement_chunks.json"
    return json.loads(path.read_text(encoding="utf-8"))
