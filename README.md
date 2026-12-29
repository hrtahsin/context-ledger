# ContextLedger

Step 6A exposes the existing policy search at `POST /api/v1/search`. It embeds
one question and returns ranked, citable sections from PostgreSQL. There is no
answer generation or relevance cutoff. Even an unrelated question can have hits.

## Run locally

Run the commands from the repository root with uv and Python 3.12.

### 1. Install the locked dependencies and run the offline tests

```bash
uv sync --locked
uv run --locked pytest -q
```

The default suite uses test doubles and the saved fixtures. It skips the live
test and needs no database, credentials or model weights. Installing the Python
packages initially may require access to the package registry.

### 2. Check the existing Step 5 environment

If you already have a working `.env`, keep it. For a new checkout, run
`cp -n .env.example .env` and edit `.env` to match your local PostgreSQL
instance. Replace the example password before starting Compose or the API.
Keep real credentials out of [the shared template](.env.example).

The API uses the same five variables as the experiments. Keep
`POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER` and
`POSTGRES_PASSWORD` in the existing, ignored `.env` file. From the host, use the
loopback address and the port published by Compose. The startup command below
loads the file with uv.

```bash
docker compose ps --all
```

If the existing `postgres` container is stopped, run `docker compose start postgres`
and wait for it to be healthy. The API expects the original Step 5 volume with
`source_documents`, `document_chunks` and pgvector. The initial Compose script
only creates the earlier `documents` table. A new empty volume will lack the
policy schema. Keep the existing volume and data in place.

The same local user must have the Step 5 `BAAI/bge-small-en-v1.5` weights in
the Sentence Transformers cache. Startup uses `local_files_only=True`. Missing
weights or invalid environment settings prevent startup. PostgreSQL is contacted
only during a valid search.

### 3. Run the optional read-only regression check

```bash
CONTEXTLEDGER_LIVE=1 HF_HUB_OFFLINE=1 uv run --locked --env-file .env pytest -q tests/test_live.py
```

This starts the FastAPI app inside the test process. It sends all five
recorded questions through the real encoder and repository, compares section
order and checks the source, page, heading and full text against the extracted
policy. It assumes the original one-policy corpus. Scores in the fixture are
rounded to four places, so the check compares ranks instead of exact scores.

### 4. Start the API

```bash
uv run --env-file .env uvicorn contextledger.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Once startup finishes, open [the interactive API docs](http://127.0.0.1:8000/docs)
or send the following request from a second terminal. Single quotes protect
`$15000` from shell expansion. Stop the server with Ctrl+C.

```bash
curl -sS http://127.0.0.1:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Can I purchase a $15000 laptop from an unapproved vendor?","k":5}'
```

Change `k` and repeat the request in the same server process.

| Requested k | Sections in rank order | Required sections found |
| --- | --- | --- |
| 3 | 3.1, 2.1, 1.3 | 2 of 3 |
| 4 | 3.1, 2.1, 1.3, 1.2 | 3 of 3 |
| 5 or omitted | 3.1, 2.1, 1.3, 1.2, 2.3 | 3 of 3 |

The approval threshold first appears at rank four. Five is a provisional
default for this small corpus. A score cutoff of 0.60 would drop section 1.2.

## Request and response

Send a JSON object with a string `query` and an optional integer `k` from 1 to
20. The response echoes the stripped question and requested limit. Each hit
contains the source filename, document ID, chunk number, page, heading, full
section body and unrounded cosine similarity. Use the pair
`(document_id, chunk_number)` as the citation key. Heading numbers can repeat
across documents.

Example from the local policy index with `k=1`. The document ID depends on the
existing database and the last digits of similarity can vary by hardware.

```json
{
  "query": "Can I purchase a $15000 laptop from an unapproved vendor?",
  "k": 1,
  "hits": [
    {
      "source": "ContextLedger_Procurement_Policy.pdf",
      "document_id": 1,
      "chunk_number": 7,
      "page": 3,
      "heading": "3.1 Which items need an asset tag",
      "content": "Register each individual piece of equipment with a unit price above $5,000 before sales tax. An item priced at exactly $5,000 is outside this rule. Apply the limit separately to each unit, even when several units appear on the same purchase order. All laptops must be registered regardless of unit price.",
      "similarity": 0.6501437425613403
    }
  ]
}
```

| Status | Meaning |
| --- | --- |
| 200 | Up to `k` hits. An empty index or no rows for this model gives `"hits": []`. |
| 422 | Missing or blank question, wrong JSON types or an out-of-range limit. Numeric strings, booleans and floats are invalid for `k`. |
| 503 | The database search failed. The client receives `{"detail":"Search index unavailable."}`. Check Compose health, environment settings and the existing schema. |

## How a search works

1. **Startup** — [api.py](src/contextledger/api.py) builds the app. Its
   lifespan reads the validated, immutable settings in
   [config.py](src/contextledger/config.py), creates a repository and loads
   the encoder once per process. The lifespan shares a `SearchService` with
   requests. Reloading or running another worker creates another model instance.
2. **Validation** — FastAPI parses the JSON using `SearchRequest`. Pydantic
   strips surrounding whitespace and checks the question and limit before any
   inference or SQL. FastAPI runs the synchronous route in its thread pool so
   blocking inference and database work stay off the event loop.
3. **Orchestration** — [search.py](src/contextledger/search.py) defines the
   result type, encoder and repository protocols, and the search operation.
   The service encodes the question first and passes the encoder's model name,
   vector and limit to the repository. This keeps the index filter tied to the
   encoder and avoids holding a database connection during inference.
4. **Encoding** — [embeddings.py](src/contextledger/embeddings.py) prepends
   the Step 5 query prefix, including its final space, and requests a normalized
   NumPy embedding. It checks that the result is one unit-length vector with
   384 dimensions. Stored document vectors are reused unchanged.
5. **Retrieval** — [repository.py](src/contextledger/repository.py) opens a
   request-scoped Psycopg connection, enables read-only transactions and
   registers pgvector. It joins the two policy tables, filters by model and
   binds the vector, model and limit as parameters. Smaller cosine distance
   ranks first. Document ID and chunk number settle ties deterministically.
   SQL computes `similarity = 1 - distance` and Psycopg maps rows to `SearchHit`.
6. **Response and cleanup** — The cursor and connection close before the API
   serializes `SearchResponse`. On a driver error, the repository logs only
   the exception class and the route returns a generic 503. The encoder stays
   available for the next request until the application lifespan ends.

## Maintaining the checks

- [test_api.py](tests/test_api.py) injects a loader and repository into
  `create_app`. A context-managed `TestClient` exercises startup and multiple
  requests without loading model weights.
- [test_embeddings.py](tests/test_embeddings.py) checks the exact prefix,
  normalization, dimensions and single-question input.
- [test_repository.py](tests/test_repository.py) checks configuration, SQL
  parameters, per-connection setup, cleanup and error redaction.
- [test_baseline.py](tests/test_baseline.py) checks the
  [original fixture](tests/fixtures/retrieval_baseline.json) against the
  processed policy. Coverage counts distinct required sections in the first
  `k` results. Divide that count by the number of required sections for
  recall at `k`. The spending and supplier runs end at three observations.
  Higher ranks are unknown. Vacation has no required sections and is excluded
  from recall.
- [test_live.py](tests/test_live.py) checks retrieval against the local corpus.
  If order changes, inspect the indexed documents, model, query prefix and SQL
  ordering before revising any recorded evidence.

## Continuous integration

[GitHub Actions](.github/workflows/ci.yml) checks pushes and pull requests on
Ubuntu using Python 3.12 from `.python-version` and uv 0.14.0. It runs Ruff
and ty on `src` and `tests`, reports offline test coverage, builds a source
distribution and wheel, and audits the locked dependencies. The workflow has
read-only access to repository contents and no deployment step.

The CI test environment omits PyTorch and its CUDA dependencies because the
offline tests inject an encoder. The audit still includes PyTorch. Use the
full `uv sync --locked` environment locally so live searches remain available.
After syncing, run the same checks from the repository root.

```bash
uv lock --check
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked ty check src tests
CONTEXTLEDGER_LIVE=0 HF_HUB_OFFLINE=1 uv run --locked pytest -q --cov=contextledger --cov-report=term-missing
uv build
uv export --locked --no-emit-project --quiet -o dist/requirements.txt
uv run --locked pip-audit --disable-pip --strict -r dist/requirements.txt
```

The audit queries PyPI for known vulnerabilities. It exports the locked
dependencies without the local package. The tests use no network services.
Keep `README.md` in Git because the build reads it for package metadata.
Other Markdown files and local environment files are ignored.

## Sample policy

The offline tests use [the extracted sections](data/processed/procurement_chunks.json)
and the saved retrieval baseline. Raw documents stay local. To repeat the
[PDF extraction experiment](experiments/04_extract_pdf.py), place the original
fictional policy at `data/raw/ContextLedger_Procurement_Policy.pdf`.
