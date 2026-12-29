# ContextLedger

[![CI](https://github.com/hrtahsin/context-ledger/actions/workflows/ci.yml/badge.svg)](https://github.com/hrtahsin/context-ledger/actions/workflows/ci.yml)

**Search internal policies in plain English and trace each result to its source.**

## Overview

ContextLedger is a local semantic search API for policies and procedures. A single
question can touch several parts of a document. For example, buying a laptop
from a new supplier may involve spending limits, vendor approval, and asset
registration. ContextLedger finds the relevant passages and returns the full
text, filename, page, and section heading for each match.

FastAPI serves the search endpoint. A local BGE model converts questions into
vectors, and PostgreSQL with pgvector ranks the indexed sections by cosine
similarity.

## Development status

**v0.1.0 · Retrieval available, answer generation in development**

The search API returns ranked passages. The next phase adds retrieval-augmented
generation (RAG) with citations. The request and response formats for
`POST /api/v1/answer` are in place and tested with a mock provider. The default
app returns HTTP 503 for valid answer requests until a provider is configured.

## Quickstart

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and Docker with Compose.
Run the commands below in a Bash-compatible shell.

### 1. Install and configure

```bash
git clone https://github.com/hrtahsin/context-ledger.git
cd context-ledger
uv sync --locked
cp -n .env.example .env
```

Set `POSTGRES_PASSWORD` in `.env` before starting PostgreSQL. The other
[example settings](.env.example) work locally if port 5432 is available.

### 2. Start PostgreSQL and index the sample policy

```bash
docker compose up -d --wait postgres
```

For a new database, create the search tables and index the nine
[sample sections](data/processed/procurement_chunks.json). The original PDF
is optional because the extracted text is included.

```bash
docker compose exec -T postgres sh -c \
  'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  < database/02_document_schema.sql

uv run --locked --env-file .env python experiments/05_policy_search.py --ingest
```

The first import downloads `BAAI/bge-small-en-v1.5` and caches it locally.
Once the policy is indexed, skip the schema and import commands on restart.

### 3. Start the API

```bash
uv run --locked --env-file .env uvicorn contextledger.api:app \
  --app-dir src --host 127.0.0.1 --port 8000
```

Open the [interactive API docs](http://127.0.0.1:8000/docs) or try the request
below in a second terminal.

## Search example

```bash
curl -sS http://127.0.0.1:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Who can approve a purchase of $15000?","k":1}'
```

The top result in the sample policy is **1.2 Who can approve a purchase** on
page 1 of `ContextLedger_Procurement_Policy.pdf`.

> A department director must approve purchases above \$10,000 and up to and including \$20,000.

`POST /api/v1/search` accepts a nonblank `query` and an optional integer `k`
from 1 to 20 (default 5). The response contains the query, the requested
limit, and an ordered `hits` array. Each hit includes a similarity score and
a `(document_id, chunk_number)` pair that identifies the source passage.

## Tests

Run the offline suite, including the [answer API](tests/test_answer_api.py)
and [service](tests/test_answers.py) tests, without PostgreSQL, model weights,
or external API keys.

```bash
uv run --locked pytest -q
```

With the sample policy indexed, check all five [reference queries](tests/fixtures/retrieval_baseline.json)
against the local database.

```bash
CONTEXTLEDGER_LIVE=1 HF_HUB_OFFLINE=1 \
  uv run --locked --env-file .env pytest -q tests/test_live.py
```

## Roadmap

- [ ] Generate answers with passage citations and flag questions with insufficient evidence.
- [ ] Evaluate retrieval accuracy, answer quality, and citation support across more policies.
- [ ] Support document uploads, updates, and version history across multiple policies.
- [ ] Combine keyword and vector search and evaluate reranking.
- [ ] Restrict search results to documents the user can access.
- [ ] Build a web interface for searching and reviewing sources.
