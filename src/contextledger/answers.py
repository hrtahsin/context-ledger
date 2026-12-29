"""Coordinate retrieval and structured answer generation."""

from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from .contracts import AnswerResponse, Citation, GeneratedAnswer
from .llm import InvalidGeneration, LLMProvider
from .search import SearchHit


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[SearchHit]: ...


@dataclass(frozen=True)
class AnswerService:
    retriever: Retriever
    provider: LLMProvider

    def answer(self, query: str, k: int) -> AnswerResponse:
        evidence = tuple(self.retriever.search(query, k))
        if not evidence:
            return AnswerResponse(
                status="insufficient_evidence",
                answer="No passages were retrieved for this question.",
                citations=(),
            )

        try:
            result = self.provider.generate(query=query, evidence=evidence)
            draft = GeneratedAnswer.model_validate(result)
        except ValidationError:
            raise InvalidGeneration from None

        # Resolve only this request's keys. Section numbers repeat across documents.
        hits = {(hit.document_id, hit.chunk_number): hit for hit in evidence}
        citations = []
        for key in draft.citations:
            hit = hits.get((key.document_id, key.chunk_number))
            if hit is None:
                raise InvalidGeneration
            citations.append(_citation(hit))
        return AnswerResponse(
            status=draft.status, answer=draft.answer, citations=tuple(citations)
        )


def _citation(hit: SearchHit) -> Citation:
    # The sample policy uses numbered headings. Keep unnumbered headings intact.
    prefix = hit.heading.partition(" ")[0]
    numbered = all(part.isdecimal() for part in prefix.split("."))
    return Citation(
        document_id=hit.document_id,
        chunk_number=hit.chunk_number,
        source=hit.source,
        page=hit.page,
        section=prefix if numbered else hit.heading,
    )
