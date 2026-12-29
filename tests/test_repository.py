from unittest.mock import MagicMock, call, patch

import numpy as np
import psycopg
import pytest
from pydantic import ValidationError

from contextledger.config import DatabaseSettings
from contextledger.repository import PostgresVectorRepository
from contextledger.search import RepositoryUnavailable


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> DatabaseSettings:
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "test")
    monkeypatch.setenv("POSTGRES_USER", "example-user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "example-password")
    return DatabaseSettings.from_env()


def test_settings_validation_hides_secrets(
    settings: DatabaseSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert settings.port == 5432
    assert "example-password" not in repr(settings)
    monkeypatch.delenv("POSTGRES_DB")
    monkeypatch.setenv("POSTGRES_PORT", "65536")
    with pytest.raises(ValidationError) as exc:
        DatabaseSettings.from_env()
    assert "POSTGRES_DB" in str(exc.value)
    assert "POSTGRES_PORT" in str(exc.value)
    assert "example-password" not in str(exc.value)


def test_read_only_connections_and_parameterized_search(
    settings: DatabaseSettings,
) -> None:
    repository = PostgresVectorRepository(settings)
    vector = np.eye(1, 384, dtype=np.float32)[0]
    connections = [MagicMock(), MagicMock()]
    with (
        patch(
            "contextledger.repository.psycopg.connect", side_effect=connections
        ) as connect,
        patch("contextledger.repository.register_vector") as register,
    ):
        for k, context in zip((3, 5), connections, strict=True):
            conn = context.__enter__.return_value
            cursor = conn.cursor.return_value.__enter__.return_value
            results = repository.search(vector, model="test-model", k=k)
            assert results is cursor.fetchall.return_value
            assert conn.read_only is True
            sql, params = cursor.execute.call_args.args
            assert params == {"vector": vector, "model": "test-model", "k": k}
            assert "WHERE d.embedding_model = %(model)s" in sql
            assert (
                "ORDER BY c.embedding <=> %(vector)s, c.document_id, c.chunk_number"
                in sql
            )
            assert "LIMIT %(k)s" in sql
            context.__exit__.assert_called_once()
    assert connect.call_count == 2
    assert register.call_args_list == [
        call(c.__enter__.return_value) for c in connections
    ]


def test_driver_failure_closes_connection_and_hides_details(
    settings: DatabaseSettings, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        patch("contextledger.repository.psycopg.connect") as connect,
        patch(
            "contextledger.repository.register_vector",
            side_effect=psycopg.OperationalError("private driver details"),
        ),
        pytest.raises(RepositoryUnavailable) as exc,
    ):
        PostgresVectorRepository(settings).search(
            np.ones(384, dtype=np.float32), model="test-model", k=1
        )
    connect.return_value.__exit__.assert_called_once()
    assert "private driver details" not in str(exc.value) + caplog.text
