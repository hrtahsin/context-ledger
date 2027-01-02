"""Request, generation and response models shared across the search and answer APIs."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .search import SearchHit

type AnswerStatus = Literal["answered", "insufficient_evidence"]


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1)
    k: int = Field(default=5, strict=True, ge=1, le=20)


class SearchResponse(BaseModel):
    query: str
    k: int
    hits: list[SearchHit]


class AnswerRequest(SearchRequest):
    # Only the retriever supplies evidence for a question.
    model_config = ConfigDict(extra="forbid")


class CitationKey(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    document_id: int = Field(gt=0)
    chunk_number: int = Field(gt=0)


class Citation(CitationKey):
    source: str
    page: int = Field(gt=0)
    section: str


class _Answer[Reference](BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    status: AnswerStatus
    answer: str = Field(min_length=1)
    citations: tuple[Reference, ...]

    @model_validator(mode="after")
    def check_citations(self) -> Self:
        if self.status == "answered" and not self.citations:
            raise ValueError("An answer requires at least one citation.")
        if self.status == "insufficient_evidence" and self.citations:
            raise ValueError(
                "An insufficient-evidence response must have no citations."
            )
        return self


class GeneratedAnswer(_Answer[CitationKey]):
    """The provider identifies passages by key, without generating source metadata."""


class AnswerResponse(_Answer[Citation]):
    """The API returns the corresponding document details with each citation."""
