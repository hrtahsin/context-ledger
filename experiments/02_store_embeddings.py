import os

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("BAAI/bge-small-en-v1.5")


documents = [
    "Purchases exceeding $10,000 require director approval.",
    "Employees receive fifteen days of paid annual leave.",
    "All new vendors must undergo compliance verification.",
    "Employees must change their passwords every 90 days.",
    "Travel expenses require receipts for reimbursement."
]


embeddings = model.encode(
    documents,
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

        for document, embedding in zip(documents, embeddings):

            cur.execute(
                """
                INSERT INTO documents (content, embedding)
                VALUES (%s, %s)
                ON CONFLICT (content)
                DO UPDATE SET embedding = EXCLUDED.embedding
                """,
                (document, embedding)
            )

print("Embeddings successfully stored.")