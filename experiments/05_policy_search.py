"""Step 5D. Run with --ingest once, then --query "your question" as needed."""
import argparse
import json
import os
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_FILE = Path("data/processed/procurement_chunks.json")


def read_sections(path):
    """Check this particular training PDF before embedding any text."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    expected = [(page, f"{page}.{part}") for page in range(1, 4) for part in range(1, 4)]
    actual = [(row["page"], row["heading"].split()[0]) for row in rows]
    if actual != expected or len({row["source"] for row in rows}) != 1:
        raise ValueError("Expected one policy with sections 1.1 through 3.3. Check Step 5B.")
    if any(not row["content"].strip() for row in rows):
        raise ValueError("Empty section found. Inspect the extracted text.")
    return rows


def ingest(conn, rows, vectors):
    # RETURNING gives us the parent ID on both the first import and subsequent runs.
    doc_id = conn.execute("""
        INSERT INTO source_documents (source_name, embedding_model)
        VALUES (%s, %s)
        ON CONFLICT (source_name) DO UPDATE
        SET embedding_model = EXCLUDED.embedding_model
        RETURNING id
    """, (rows[0]["source"], MODEL)).fetchone()[0]

    # Each section gets its own vector. A repeat import updates the same nine keys.
    for number, (row, vector) in enumerate(zip(rows, vectors, strict=True), start=1):
        conn.execute("""
            INSERT INTO document_chunks
                (document_id, chunk_number, page_number, heading, content, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id, chunk_number) DO UPDATE SET
                page_number = EXCLUDED.page_number,
                heading = EXCLUDED.heading,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding
        """, (doc_id, number, row["page"], row["heading"], row["content"], vector))


def search(conn, query_vector):
    # Rank by ascending cosine distance and display similarity for comparison.
    return conn.execute("""
        SELECT d.source_name, c.page_number, c.heading, c.content,
               1 - (c.embedding <=> %s) AS similarity
        FROM document_chunks AS c
        JOIN source_documents AS d ON d.id = c.document_id
        WHERE d.embedding_model = %s
        ORDER BY c.embedding <=> %s, c.document_id, c.chunk_number
        LIMIT 9
    """, (query_vector, MODEL, query_vector)).fetchall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--ingest", action="store_true")
    action.add_argument("--query", help="Retrieve three relevant policy sections")
    args = parser.parse_args()
    if not args.ingest and not args.query.strip():
        parser.error("Enter a nonempty question.")

    import psycopg
    from pgvector.psycopg import register_vector
    from sentence_transformers import SentenceTransformer

    # Finish model work before opening the database transaction.
    if args.ingest:
        rows = read_sections(CHUNK_FILE)
        texts = [row["heading"] + "\n" + row["content"] for row in rows]
    else:
        texts = [PREFIX + args.query.strip()]

    model = SentenceTransformer(MODEL)
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    if vectors.shape != (len(texts), 384):
        raise ValueError(f"Unexpected embedding shape: {vectors.shape}")

    with psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    ) as conn:
        register_vector(conn)
        if args.ingest:
            ingest(conn, rows, vectors)
        else:
            results = search(conn, vectors[0])

    if args.ingest:
        print(f"Saved {len(rows)} sections from {rows[0]['source']}.")
    elif not results:
        print("No sections found for this embedding model. Run --ingest first.")
    else:
        for source, page, heading, content, score in results:
            print(f"\n{score:.4f} | {source} | Page {page} | {heading}")
            print(content)


if __name__ == "__main__":
    main()
