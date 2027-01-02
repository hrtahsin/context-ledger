"""Opt-in, billable demonstration against the indexed fictional procurement policy."""

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TypedDict

from fastapi.testclient import TestClient

from contextledger.api import create_app
from contextledger.contracts import AnswerResponse, GeneratedAnswer
from contextledger.llm import LLMProvider
from contextledger.openai_provider import openai_provider_from_env
from contextledger.search import SearchHit

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("spending", 3),
    ("supplier", 3),
    ("laptop", 3),
    ("laptop", 4),
    ("laptop", 5),
    ("laptop_typo", 5),
    ("vacation", 5),
)


@dataclass(frozen=True)
class Scenario:
    name: str
    query: str
    k: int
    expected_rank: tuple[str, ...]
    required_sections: tuple[str, ...]

    @property
    def expected_status(self) -> str:
        return "answered" if self.required_sections else "insufficient_evidence"


def scenarios() -> list[Scenario]:
    fixture = ROOT / "tests/fixtures/retrieval_baseline.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in data["cases"]}
    runs = []
    for name, k in CASES:
        case = cases[name]
        rank = tuple(row["section"] for row in case["observed"][:k])
        # At k=3 the laptop's spending rule is deliberately withheld.
        required = (
            () if (name, k) == ("laptop", 3) else tuple(case["required_sections"])
        )
        runs.append(Scenario(name, case["query"], k, rank, required))
    return runs


@dataclass
class SampleOnly:
    """Check the actual outbound evidence in this sequential demo, without a second search."""

    provider: LLMProvider
    policy: list[dict[str, object]]
    evidence: tuple[SearchHit, ...] = ()

    def generate(
        self, *, query: str, evidence: tuple[SearchHit, ...]
    ) -> GeneratedAnswer:
        for hit in evidence:
            passage = {
                "source": hit.source,
                "page": hit.page,
                "heading": hit.heading,
                "content": hit.content,
            }
            if not 1 <= hit.chunk_number <= len(self.policy) or (
                self.policy[hit.chunk_number - 1] != passage
            ):
                raise RuntimeError("Unexpected passage. No request sent for this case.")
        self.evidence = evidence
        return self.provider.generate(query=query, evidence=evidence)


class Measurement(TypedDict):
    case: str
    query: str
    k: int
    elapsed_ms: int
    retrieved: tuple[str, ...]
    expected_status: str
    required_sections: tuple[str, ...]
    response: dict[str, object]
    checks: dict[str, bool]


def assess(
    case: Scenario,
    evidence: tuple[SearchHit, ...],
    result: AnswerResponse,
    elapsed_ms: int,
) -> Measurement:
    """Check observable properties. Meaning and factual support require review."""
    rank = tuple(h.heading.split()[0] for h in evidence)
    retrieved = {
        (h.document_id, h.chunk_number, h.source, h.page, h.heading.split()[0])
        for h in evidence
    }
    cited = {
        (c.document_id, c.chunk_number, c.source, c.page, c.section)
        for c in result.citations
    }
    checks = {
        "ranking": rank == case.expected_rank,
        "status": result.status == case.expected_status,
    }
    if case.required_sections:
        checks["required_sections_cited"] = set(case.required_sections) <= {
            c.section for c in result.citations
        }
    if cited:
        checks["unique_retrieved_citations"] = cited <= retrieved and len(cited) == len(
            result.citations
        )
    if case.name == "vacation":
        checks["no_digits"] = not any(ch.isdigit() for ch in result.answer)
    return Measurement(
        case=case.name,
        query=case.query,
        k=case.k,
        elapsed_ms=elapsed_ms,
        retrieved=rank,
        expected_status=case.expected_status,
        required_sections=case.required_sections,
        response=result.model_dump(mode="json"),
        checks=checks,
    )


def measure(client: TestClient, guard: SampleOnly, case: Scenario) -> Measurement:
    guard.evidence = ()
    start = perf_counter()
    response = client.post("/api/v1/answer", json={"query": case.query, "k": case.k})
    elapsed_ms = round((perf_counter() - start) * 1000)
    if response.status_code != 200 or len(guard.evidence) != case.k:
        raise RuntimeError(
            f"{case.name} k={case.k}: incomplete live run (HTTP {response.status_code})."
        )
    result = AnswerResponse.model_validate(response.json())
    return assess(case, guard.evidence, result, elapsed_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Send seven sample requests to OpenAI. API charges apply.",
    )
    parser.parse_args()
    policy = ROOT / "data/processed/procurement_chunks.json"
    logger = logging.getLogger("contextledger.openai_provider")
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    with openai_provider_from_env() as provider:
        if provider is None:
            raise SystemExit("Set OPENAI_API_KEY for the live demonstration.")
        if str(provider.client.base_url).rstrip("/") != "https://api.openai.com/v1":
            raise SystemExit("This demonstration requires the OpenAI API endpoint.")
        guard = SampleOnly(provider, json.loads(policy.read_text(encoding="utf-8")))
        started = datetime.now(UTC).isoformat()
        with TestClient(create_app(llm_provider=guard)) as client:
            results = [measure(client, guard, case) for case in scenarios()]
    passed = sum(all(row["checks"].values()) for row in results)
    report = {
        "started_utc": started,
        "model": provider.model,
        "cases": len(results),
        "passed_automated_checks": passed,
        "median_elapsed_ms": median(row["elapsed_ms"] for row in results),
        "results": results,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
