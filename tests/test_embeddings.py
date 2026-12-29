from unittest.mock import Mock

import numpy as np
import pytest

from contextledger.embeddings import EmbeddingService


def test_embedding_encodes_only_the_prefixed_question() -> None:
    model = Mock()
    model.encode.return_value = np.eye(1, 384, dtype=np.float32)
    vector = EmbeddingService(model).embed_query("Who approves?")
    model.encode.assert_called_once_with(
        ["Represent this sentence for searching relevant passages: Who approves?"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    np.testing.assert_array_equal(vector, model.encode.return_value[0])


@pytest.mark.parametrize("shape", [(1, 768), (2, 384), (1, 384)])
def test_rejects_wrong_shape_or_unnormalized_vectors(shape: tuple[int, int]) -> None:
    model = Mock()
    model.encode.return_value = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValueError, match="normalized"):
        EmbeddingService(model).embed_query("question")
