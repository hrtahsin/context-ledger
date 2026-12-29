"""Provider-independent interface for structured answers."""

from typing import Protocol

from .contracts import GeneratedAnswer
from .search import SearchHit


class GenerationUnavailable(Exception):
    """The provider could not complete the request."""


class InvalidGeneration(Exception):
    """The provider returned an unusable answer."""


class LLMProvider(Protocol):
    def generate(
        self, *, query: str, evidence: tuple[SearchHit, ...]
    ) -> GeneratedAnswer:
        """Answer using only the supplied passages, in retrieval order."""
        ...
