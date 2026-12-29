import os

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("BAAI/bge-small-en-v1.5")


query = "Who authorizes an expensive equipment purchase?"


query_embedding = model.encode(
    "Represent this sentence for searching relevant passages: "
    + query,
    normalize_embeddings=True
)


with psycopg.connect(
    host=os.environ["POSTGRES_HOST"],
    port=os.environ["POSTGRES_PORT"],
    dbname=os.environ["POSTGRES_DB"],
    user=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"]
) as conn:

    register_vector(conn)

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT
                id,
                content,
                1 - (embedding <=> %s) AS similarity

            FROM documents

            ORDER BY embedding <=> %s

            LIMIT 5
            """,
            (query_embedding, query_embedding)
        )

        results = cur.fetchall()


for document_id, content, similarity in results:
    print(f"{similarity:.4f} | {content}")