"""Search contracts shared by the HTTP, embedding and PostgreSQL adapters."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

type Vector = NDArray[np.float32]


@dataclass(frozen=True)
class SearchHit:
    source: str
    document_id: int
    chunk_number: int
    page: int
    heading: str
    content: str
    similarity: float


class RepositoryUnavailable(Exception):
    """The index could not be queried."""


class QueryEncoder(Protocol):
    @property
    def model_name(self) -> str: ...

    def embed_query(self, query: str) -> Vector: ...


class VectorRepository(Protocol):
    def search(self, vector: Vector, *, model: str, k: int) -> list[SearchHit]: ...


@dataclass(frozen=True)
class SearchService:
    encoder: QueryEncoder
    repository: VectorRepository

    def search(self, query: str, k: int) -> list[SearchHit]:
        # Finish inference before opening a database connection.
        vector = self.encoder.embed_query(query)
        return self.repository.search(vector, model=self.encoder.model_name, k=k)
