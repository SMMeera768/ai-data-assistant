# AI Data Assistant API

An API that answers questions about India's hourly air-quality readings, built on the
database from [Project 1: aqi-pipeline](https://github.com/SMMeera768/aqi-pipeline).
The goal is plain-English questions ("Which Delhi stations had the highest PM2.5 last
night?") answered from real data, with guardrails so the AI can never change or overload
the database.

## Status

| Step | What it adds | Status |
| --- | --- | --- |
| 1 | FastAPI read-only API, `aqi_reader` database role | Done |
| 2 | API keys and rate limiting | Done |
| 3 | LLM client (free provider, fake model for tests) | Done |
| 4 | Text-to-SQL with guardrails (sqlglot) | Done |
| 5 | RAG over project notes with pgvector | Done |
| 6 | `/ask` endpoint: route each question to SQL or RAG | Done |
| 7 | Evaluation set run in CI | Done (router layer still to run) |
| 8 | MCP server | Not started |
| 9 | Streamlit chat page | Not started |
| 10 | Docker image and deployment | Not started (deploy waits on AWS) |

## Endpoints

| Method and path | Returns |
| --- | --- |
| `GET /health` | Database status and the newest reading's time |
| `GET /stations?city=&state=&limit=&offset=` | Stations, filtered, 50 a page (max 200) |
| `GET /stations/{id}/latest` | The newest reading of each pollutant at one station |
| `GET /cities/{city}/trend?pollutant=NO2&hours=24` | Hourly city averages over the last N hours (max 168) |
| `POST /query` `{"question": "..."}` | The LLM writes SQL, the SQL is checked, then run read-only: returns the SQL, columns and rows |
| `POST /explain` `{"question": "..."}` | Answers questions about the project from its own notes, citing numbered sources |
| `POST /ask` `{"question": "..."}` | **Start here.** Routes the question to the data, the notes, both, or declines; returns the answer, route, SQL, rows, sources and model calls used |

Every endpoint except `/health` needs an API key in the `X-API-Key` header. A missing,
wrong or revoked key gets `401`; going over the key's limit gets `429` with a
`Retry-After` header.

Interactive docs: `http://127.0.0.1:8000/docs` (use **Authorize** to enter a key).

## API keys

```powershell
python -m scripts.manage_keys create demo --rpm 30   # prints the key once
python -m scripts.manage_keys list
python -m scripts.manage_keys revoke demo
```

Only a SHA-256 hash of each key is stored, in `assistant.api_key`. The rate limit is a
60-second sliding window per key, kept in the server's memory.

Values keep the source's units, which are **unverified** (they may be AQI sub-indices).
Every reading response says so. `NA` in the source is `null` here.

## Safety: three locks on the database

1. The API logs in as `aqi_reader`, which has only `SELECT` grants.
2. That role is read-only by default and has a 5-second statement timeout.
3. The API's connection string sets the same two settings again.

User input is always passed as query parameters, never pasted into SQL.

## Run it

Needs Project 1's `aqi_postgres` container running with data loaded.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env        # then fill in the passwords
python scripts/create_reader.py   # runs sql/001-002, sets aqi_reader's password
python -m scripts.manage_keys create me
uvicorn app.main:app --reload
```

## One endpoint for everything (Step 6)

```powershell
python -m scripts.ask "Which city had the highest average NO2 in the latest hour?"
python -m scripts.ask "Which 3 states have the most stations, and why might some readings be NA?"
```

| Route | When | Model calls |
| --- | --- | --- |
| `data` | Numbers from the readings | 3 (route, SQL, summary) |
| `notes` | How or why the project works | 2 (route, answer) |
| `both` | Numbers and an explanation | 5 (route, SQL, summary, notes, combine) |
| `other` | Anything else | 1 (route) |

## Evaluation (Step 7)

32 questions with known answers in `evals/cases.json`, scored in five layers. Latest scores
are in [`evals/REPORT.md`](evals/REPORT.md); every scored answer is kept in `evals/runs/`.

```powershell
python -m scripts.run_evals                  # all layers; resumes where it stopped
python -m scripts.run_evals --layers sql     # one layer
python -m scripts.run_evals --rescore        # re-check saved SQL answers, no model calls
```

SQL answers are scored by running the model's query and a gold query and comparing results
(extra columns and rounding allowed). CI checks that every gold query passes the guard and
runs, and tests the scorer itself; the live runs use the real model.

## Questions in English (Step 4)

```powershell
python -m scripts.ask "Which 5 stations had the highest PM2.5 in the latest hour?"
```

The model's SQL must pass `app/sql_guard.py` before it runs:

- exactly one statement, and it must be a `SELECT` (or `UNION` of them)
- no `INSERT`/`UPDATE`/`DELETE`/DDL anywhere, including inside `WITH`; no `INTO`, `FOR UPDATE`, `SET`, `COPY`
- only these tables: the `v_` views, `mv_station_daily`, `dim_station`, `dim_pollutant`, `fact_reading`
- no `pg_*` functions (`pg_sleep`, `pg_read_file`...), `dblink`, `set_config`, `query_to_xml`
- `LIMIT 200` added when missing or larger; comments removed

It then runs in a `READ ONLY` transaction with a 3-second timeout, as `aqi_reader`. If
the check or the database rejects the SQL, the model sees the error once and tries again.

## Questions about the project (Step 5, RAG)

```powershell
python -m scripts.ingest_docs        # split knowledge/*.md, README.md, PROBLEMS.md into chunks
python -m scripts.explain "Why are the pollutant units unverified?"
```

Notes are stored in `assistant.doc_chunk` (125 chunks today). Search is **hybrid**:
PostgreSQL full-text search plus pgvector cosine similarity, merged with reciprocal rank
fusion. The model may answer only from the retrieved notes and must cite them as `[1]`.

Vector search needs the `vector` extension: use the `pgvector/pgvector:pg16` Docker image
and set `EMBED_PROVIDER=gemini` with a free `GEMINI_API_KEY`. Without it, keyword search
alone still works.

## LLM provider

`app/llm.py` talks to any OpenAI-style chat API over plain HTTPS (`httpx`), with retries,
a timeout, a daily call budget and JSON answers checked by Pydantic. Set in `.env`:

| `LLM_PROVIDER` | Cost | Notes |
| --- | --- | --- |
| `fake` (default) | ₹0 | Used by every test and by CI; no key |
| `groq` | ₹0 on the free plan | Key from console.groq.com; default model `openai/gpt-oss-20b` |
| `gemini` | ₹0 on the free tier | Key from Google AI Studio; set `LLM_MODEL`; free-tier prompts may be used by Google |

## Tests

```powershell
python -m pytest -v      # makes and drops its own throwaway database
ruff check app scripts tests
```

`tests/schema/` is a copy of Project 1's `sql/001`–`005`, so tests and CI do not need the
other repository.
