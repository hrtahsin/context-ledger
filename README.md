# ContextLedger

[![CI](https://github.com/hrtahsin/context-ledger/actions/workflows/ci.yml/badge.svg)](https://github.com/hrtahsin/context-ledger/actions/workflows/ci.yml)

**Search internal policies in plain English and get answers with passage citations.**

## Overview

ContextLedger is a retrieval-augmented generation (RAG) API for policies and
procedures. A single question can touch several parts of a document. For
example, buying a laptop from a new supplier may involve spending limits,
vendor approval, and asset registration. ContextLedger finds the relevant
passages and returns the full text, filename, page, and section heading for
each match.

FastAPI serves two endpoints. Both use a local BGE model to convert questions
into vectors and PostgreSQL with pgvector to rank sections by cosine similarity.
Search runs locally. The optional answer endpoint uses the OpenAI Responses API
to generate an answer from the retrieved passages.

## Development status

**v0.1.0 · Local search and optional OpenAI answers**

The OpenAI provider checks that each cited excerpt occurs verbatim in the
passage identified by its document and chunk IDs. The API resolves the page,
section and filename locally. Review the wording before acting on an answer.
An exact excerpt can still be misinterpreted.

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

For answer generation, set `OPENAI_API_KEY` in the local `.env` file and restart
the API after changes. Keep the key out of source control. Leave it blank for
local search only. Without a key, valid answer requests return HTTP 503.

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

## Answer example

`POST /api/v1/answer` accepts the same `query` and `k` as search. When retrieval
finds passages, this endpoint sends the question, passage text, headings and
document and chunk IDs to OpenAI. Requests can incur API charges. The client
sets `store=false`. Review [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data)
before using confidential documents.

```bash
curl -sS http://127.0.0.1:8000/api/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"Who can approve a purchase of $15000?","k":1}'
```

An `answered` response includes an answer and citations with the source filename,
page, section, document ID and chunk number. An `insufficient_evidence` response
explains what is missing and has an empty citation list. An empty search result
skips the OpenAI request entirely.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OPENAI_MODEL` | `gpt-6-luna` | Responses model supporting Structured Outputs and low reasoning effort |
| `OPENAI_TIMEOUT_SECONDS` | `30` | Timeout per network operation, greater than 0 and up to 120 seconds |
| `OPENAI_MAX_OUTPUT_TOKENS` | `1024` | Output budget of 16 to 4096 tokens, including reasoning tokens |
| `OPENAI_MAX_RETRIES` | `0` | Up to 2 automatic retries for transient failures |

The provider logs token counts at INFO level. Invalid requests return HTTP 422.
Unusable output, a mismatched excerpt or an unknown or duplicate citation
returns HTTP 502. Database and provider availability errors return HTTP 503.

## Live grounding demonstration

The [recorded results](experiments/results/grounded_answers.json) contain two
passes over seven cases from one fictional policy. All 14 requests returned the
expected status. The 10 answers cited all required sections and the four
abstentions returned no citations. These examples also informed prompt design.

The same laptop question illustrates how evidence changes the answer.

| Passages | Evidence | Observed response |
| --- | --- | --- |
| 3 | Supplier and asset rules, no approval range | Identifies the missing approval level |
| 4 | Section 1.2 adds the approval range | Requires an Active vendor, department director approval and separate registration |
| 5 | Section 2.3 adds the relationship between approvals | Keeps the same three requirements |

With the local sample indexed and a key configured, run the demonstration from
the repository root. It uses FastAPI in process and makes **seven billable
OpenAI requests** with the default retry setting. It checks each outgoing
passage against the sample file before sending it.

```bash
HF_HUB_OFFLINE=1 uv run --locked --env-file .env python -m experiments.grounded_answers --live
```

The JSON output shows retrieval order, answers, citations, checks and endpoint
latency. Token counts go to standard error. A failed check produces a nonzero
exit code. Compare answer text with the [policy](data/processed/procurement_chunks.json)
to assess meaning. The automated checks cover citation identity, section
coverage, expected status, retrieval order and a numeric check for the unrelated
vacation question.

## Tests

Run the offline suite without PostgreSQL, model weights or API credentials.
The [provider tests](tests/test_openai_provider.py) use the OpenAI SDK with
an in-memory HTTP transport. No test sends a request to OpenAI.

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

- [ ] Evaluate individual claims against independently reviewed examples.
- [ ] Evaluate retrieval accuracy, answer quality, and citation support across more policies.
- [ ] Support document uploads, updates, and version history across multiple policies.
- [ ] Combine keyword and vector search and evaluate reranking.
- [ ] Restrict search results to documents the user can access.
- [ ] Build a web interface for searching and reviewing sources.
