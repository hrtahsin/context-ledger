"""Local query encoding compatible with the Step 5 policy vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np

from .search import Vector

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DIMENSIONS = 384


@dataclass(frozen=True)
class EmbeddingService:
    model_name: ClassVar[str] = "BAAI/bge-small-en-v1.5"
    model: SentenceTransformer

    @classmethod
    def load(cls) -> Self:
        # Keep model imports and initialization out of module import and offline tests.
        from sentence_transformers import SentenceTransformer

        return cls(SentenceTransformer(cls.model_name, local_files_only=True))

    def embed_query(self, query: str) -> Vector:
        vectors = self.model.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        if vectors.shape != (1, DIMENSIONS) or not np.isclose(
            np.linalg.norm(vectors[0]), 1.0, atol=1e-4
        ):
            raise ValueError("Expected one normalized 384-dimensional query vector.")
        return vectors[0]
