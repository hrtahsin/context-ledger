"""Read-only pgvector retrieval over the existing document index."""

import logging
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import class_row

from .config import DatabaseSettings
from .search import RepositoryUnavailable, SearchHit, Vector

logger = logging.getLogger(__name__)

SEARCH_SQL = """
    SELECT d.source_name AS source, c.document_id, c.chunk_number,
           c.page_number AS page, c.heading, c.content,
           1 - (c.embedding <=> %(vector)s) AS similarity
    FROM document_chunks AS c
    JOIN source_documents AS d ON d.id = c.document_id
    WHERE d.embedding_model = %(model)s
    ORDER BY c.embedding <=> %(vector)s, c.document_id, c.chunk_number
    LIMIT %(k)s
"""


@dataclass(frozen=True)
class PostgresVectorRepository:
    settings: DatabaseSettings

    def search(self, vector: Vector, *, model: str, k: int) -> list[SearchHit]:
        try:
            with psycopg.connect(
                host=self.settings.host,
                port=self.settings.port,
                dbname=self.settings.dbname,
                user=self.settings.user,
                password=self.settings.password.get_secret_value(),
                connect_timeout=5,
            ) as conn:
                conn.read_only = True
                register_vector(conn)
                with conn.cursor(row_factory=class_row(SearchHit)) as cursor:
                    cursor.execute(
                        SEARCH_SQL, {"vector": vector, "model": model, "k": k}
                    )
                    return cursor.fetchall()
        except psycopg.Error as exc:
            # Driver messages can include connection details and SQL parameters.
            logger.warning("PostgreSQL search failed (%s)", type(exc).__name__)
            raise RepositoryUnavailable from None
