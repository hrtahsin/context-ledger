BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS source_documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_name TEXT NOT NULL UNIQUE,
    embedding_model TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_chunks (
    document_id BIGINT NOT NULL REFERENCES source_documents(id),
    chunk_number INTEGER NOT NULL CHECK (chunk_number > 0),
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    heading TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,

    PRIMARY KEY (document_id, chunk_number)
);

COMMIT;