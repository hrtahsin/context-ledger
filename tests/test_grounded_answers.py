"""Offline checks for the opt-in procurement demonstration."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from contextledger.contracts import AnswerResponse, Citation
from contextledger.llm import LLMProvider
from contextledger.search import SearchHit
from experiments.grounded_answers import SampleOnly, assess, main, scenarios

HIT = SearchHit("sample.pdf", 1, 1, 1, "1.2 Approval", "Director approval.", 0.7)


def test_demo_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["grounded_answers"])
    monkeypatch.setattr(
        "experiments.grounded_answers.openai_provider_from_env", pytest.fail
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_sample_guard_blocks_other_passages_before_generation() -> None:
    upstream = Mock(spec=LLMProvider)
    guard = SampleOnly(
        upstream,
        [
            {
                "source": HIT.source,
                "page": HIT.page,
                "heading": HIT.heading,
                "content": HIT.content,
            }
        ],
    )
    for altered in (
        replace(HIT, source="other.pdf"),
        replace(HIT, content="Different passage."),
        replace(HIT, chunk_number=0),
    ):
        with pytest.raises(RuntimeError, match="Unexpected passage"):
            guard.generate(query="Question", evidence=(HIT, altered))
    upstream.generate.assert_not_called()
    guard.generate(query="Question", evidence=(HIT,))
    upstream.generate.assert_called_once_with(query="Question", evidence=(HIT,))
    assert guard.evidence == (HIT,)


def test_laptop_cases_straddle_the_missing_rule() -> None:
    cases = [case for case in scenarios() if case.name == "laptop"]
    assert [(case.k, case.expected_status) for case in cases] == [
        (3, "insufficient_evidence"),
        (4, "answered"),
        (5, "answered"),
    ]
    assert "1.2" not in cases[0].expected_rank
    for case in cases[1:]:
        assert set(case.required_sections) == {"1.2", "2.1", "3.1"}
        assert set(case.required_sections) <= set(case.expected_rank)


def test_wrong_source_is_flagged_even_if_section_matches() -> None:
    case = next(case for case in scenarios() if case.name == "spending")
    citation = Citation(
        document_id=2, chunk_number=1, source=HIT.source, page=1, section="1.2"
    )
    answer = AnswerResponse(
        status="answered", answer="Director approval.", citations=(citation,)
    )
    checks = assess(case, (HIT,), answer, 15)["checks"]
    assert checks["required_sections_cited"]
    assert not checks["unique_retrieved_citations"]
    assert not checks["ranking"]


def test_abstention_does_not_get_credit_for_missing_required_sections() -> None:
    result = AnswerResponse(
        status="insufficient_evidence",
        answer="The passages do not support 3 days.",
        citations=(),
    )
    for case in scenarios():
        checks = assess(case, (HIT,), result, 10)["checks"]
        if case.required_sections:
            assert not checks["status"]
            assert not checks["required_sections_cited"]
        if case.name == "vacation":
            assert checks["status"]
            assert not checks["no_digits"]
            assert "required_sections_cited" not in checks
