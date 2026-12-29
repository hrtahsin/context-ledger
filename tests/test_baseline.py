"""Check the recorded Step 5 evidence without recomputing embeddings."""

from typing import Any

from contextledger.embeddings import DIMENSIONS, QUERY_PREFIX, EmbeddingService

# Number of required sections retrieved at each recorded k, starting at k=1.
# The vacation question has no relevant sections, so recall is undefined.
EXPECTED = {
    "spending": (["1.2"], [1, 1, 1]),
    "supplier": (["2.1"], [1, 1, 1]),
    "laptop": (["1.2", "2.1", "3.1"], [1, 2, 2, 3, 3, 3, 3, 3, 3]),
    "laptop_typo": (["1.2", "2.1", "3.1"], [1, 1, 2, 3, 3, 3, 3, 3, 3]),
    "vacation": ([], None),
}


def test_corpus_and_embedding_contract(
    baseline: dict[str, Any], policy: list[dict[str, Any]]
) -> None:
    assert baseline["model"] == EmbeddingService.model_name
    assert baseline["dimensions"] == DIMENSIONS == 384
    assert baseline["normalized"] is True
    assert baseline["distance"] == "cosine"
    assert baseline["query_prefix"] == QUERY_PREFIX
    assert QUERY_PREFIX.endswith(" ")
    assert {row["source"] for row in policy} == {baseline["source"]}
    sections = {
        row["heading"].split()[0]: {"heading": row["heading"], "page": row["page"]}
        for row in policy
    }
    assert len(sections) == len(policy) == 9
    assert sections == baseline["sections"]


def test_labels_rankings_and_coverage(baseline: dict[str, Any]) -> None:
    cases = baseline["cases"]
    assert sorted(case["id"] for case in cases) == sorted(EXPECTED)
    assert len({case["query"] for case in cases}) == len(cases)
    for case in cases:
        required, coverage = EXPECTED[case["id"]]
        assert case["required_sections"] == required
        assert case["expected_behavior"] == ("answer" if required else "abstain")
        assert set(required) <= baseline["sections"].keys()

        ranking = [row["section"] for row in case["observed"]]
        scores = [row["similarity"] for row in case["observed"]]
        assert len(set(ranking)) == len(ranking)
        assert set(ranking) <= baseline["sections"].keys()
        assert scores == sorted(scores, reverse=True)
        assert all(-1 <= score <= 1 for score in scores)
        if coverage is None:
            assert len(ranking) == 9 and ranking[0] == "3.2"
            continue

        observed = [
            len(set(required).intersection(ranking[:k]))
            for k in range(1, len(ranking) + 1)
        ]
        assert observed == coverage, case["id"]
