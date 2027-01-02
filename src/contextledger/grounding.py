"""Require source text behind generated citation keys before returning an answer."""

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .contracts import AnswerStatus, CitationKey, GeneratedAnswer
from .llm import InvalidGeneration
from .search import SearchHit


class QuotedCitation(CitationKey):
    quote: str = Field(min_length=1)


class GroundedDraft(BaseModel):
    """Select evidence before writing the answer. Excerpts stay internal."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    status: AnswerStatus
    citations: tuple[QuotedCitation, ...]
    answer: str

    def verify(self, evidence: tuple[SearchHit, ...]) -> GeneratedAnswer:
        # An exact quote establishes provenance. Its interpretation still needs review.
        passages = {(h.document_id, h.chunk_number): h.content for h in evidence}
        keys = []
        for citation in self.citations:
            pair = (citation.document_id, citation.chunk_number)
            passage = passages.pop(pair, None)
            quote = citation.quote.strip()
            if passage is None or not quote or quote not in passage:
                raise InvalidGeneration
            keys.append(CitationKey(document_id=pair[0], chunk_number=pair[1]))
        try:
            return GeneratedAnswer(
                status=self.status, answer=self.answer, citations=tuple(keys)
            )
        except ValidationError:
            raise InvalidGeneration from None
