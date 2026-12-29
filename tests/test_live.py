"""Opt-in regression test on the original local Step 5 index."""

import os
from typing import Any

import pytest
from fastapi.testclient import TestClient

from contextledger.api import app


@pytest.mark.skipif(
    os.getenv("CONTEXTLEDGER_LIVE") != "1",
    reason="Set CONTEXTLEDGER_LIVE=1 to query the local policy index.",
)
def test_policy_rankings(
    baseline: dict[str, Any], policy: list[dict[str, Any]]
) -> None:
    with TestClient(app) as client:
        for case in baseline["cases"]:
            expected = [row["section"] for row in case["observed"]]
            response = client.post(
                "/api/v1/search", json={"query": case["query"], "k": len(expected)}
            )
            assert response.status_code == 200, case["id"]
            hits = response.json()["hits"]
            assert [hit["heading"].split()[0] for hit in hits] == expected, case["id"]
            assert len({(h["document_id"], h["chunk_number"]) for h in hits}) == len(
                hits
            )
            for hit in hits:
                assert 1 <= hit["chunk_number"] <= len(policy)
                section = policy[hit["chunk_number"] - 1]
                for key in ("source", "page", "heading", "content"):
                    assert hit[key] == section[key], case["id"]
