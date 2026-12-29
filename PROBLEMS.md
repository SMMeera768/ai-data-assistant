# Problems log

## Step 1: read-only API

| Problem | Cause | Fix |
| --- | --- | --- |
| Commands could not run on the laptop | The laptop lacks the 17 GB of free disk the remote shell needs (same as Project 1) | Built and tested in Claude's cloud workspace; Claude Code on the laptop runs the handover |
| The cloud copy of the database was empty after a pause | The workspace's PostgreSQL had restarted without the old database | Rebuilt it from Project 1's 4 raw snapshots: same 15,356 readings and 567 stations |
| `ALTER ROLE ... PASSWORD %s` cannot take a parameter | PostgreSQL only accepts parameters in SELECT/INSERT/UPDATE/DELETE-type statements | `psycopg.sql.Literal` quotes the password safely |
| `GRANT CONNECT ON DATABASE aqi` would fail on test databases | The database name was fixed in the SQL | `format('... %I', current_database())` inside a `DO` block |
| Lines too long and import order | ruff rules E501 and I001 | Split long SQL strings; `ruff check --fix` |
| Groq's free limits are lower than expected | Groq's rate-limit page now shows about 100 requests a day per model | Decided in Step 3: the code works with any OpenAI-compatible provider, and tests use a fake model |

## Step 2: API keys and rate limiting

| Problem | Cause | Fix |
| --- | --- | --- |
| The cloud database stopped between steps | The workspace's PostgreSQL service stops when the workspace restarts | `service postgresql start`; the data was still there (15,356 readings) |
| A test expected `InsufficientPrivilege` but got `ReadOnlySqlTransaction` | `SET default_transaction_read_only = off` ran inside a transaction that had already started read-only | `conn.commit()` after the `SET`, so the next statement starts a new transaction |
| `python scripts/manage_keys.py` failed with `No module named 'app'` | Running a file by path puts only `scripts/` on the import path | Run it as a module: `python -m scripts.manage_keys` |
| A first draft also compared hashes with `hmac.compare_digest` | Looked like timing-attack protection, but the database had already compared the hashes | Removed it; the code comment explains why lookup by hash is enough |

## Step 3: LLM client

| Problem | Cause | Fix |
| --- | --- | --- |
| No real model could be called while building | No provider key exists yet, and the project must stay at ₹0 | The client is tested against `httpx.MockTransport`, a fake HTTP server; a live call is a separate check once a free key is in `.env` |
| Groq's free plan allows about 100 calls a day | Free-tier limit | `DailyBudget` stops at 90 calls, so a demo never hits the provider's cap mid-way |
| Provider error messages can repeat request details | Some APIs echo the request in their error body | Errors keep only the HTTP status code; a test checks the key never appears |
| `httpx` was only a test dependency | Step 1 used it only through FastAPI's TestClient | Moved to `requirements.txt`, since the app now uses it |

## Running on the laptop

| Problem | Cause | Fix |
| --- | --- | --- |
| Claude's laptop shell could not start | It needs about 17 GB free on C:, which had 15.8 GB | Space was freed on C:; the shell then installed itself |
| The laptop shell cannot reach the `aqi_postgres` Docker container | The shell is a separate Linux system; its `localhost` is not Windows' `localhost` | A PostgreSQL 16 from the `pgserver` pip package inside that shell, loaded with Project 1's same 4 snapshots |
| `pkill -f uvicorn` stopped the whole command | The pattern also matched the shell running the command | Stop the server by its own process instead |
| git needs to delete its lock files | Deleting in connected folders is off by default | One permission for `H:\ai-data-assistant`; nothing else is deleted |

## Step 4: questions to checked SQL

| Problem | Cause | Fix |
| --- | --- | --- |
| A test showed a comment could carry text such as `; DELETE ...` into the final SQL | sqlglot keeps comments when it writes SQL back out | `sql(comments=False)`: comments are dropped; harmless anyway, but nothing should hide in the output |
| The retry test saw the second prompt inside the first recorded call | `messages += [...]` changed the same list the fake model had stored | Build a new list (`[*messages, ...]`) for the retry |
| sqlglot printed a warning for `SET ROLE ...` | It parses unknown statements as a generic `Command` and warns | Its logger is set to ERROR; `Command` is refused by the checker anyway |
| No real model has written SQL yet | No free API key in `.env` yet | The flow is tested with a fake model; the real check runs with `scripts/ask.py` once the key is added |

## Step 5: answers from the project notes (RAG)

| Problem | Cause | Fix |
| --- | --- | --- |
| `CREATE EXTENSION vector` failed in Claude's workspace | Only a superuser may create it | The owner was made a superuser there, as in Docker; the migration now skips vectors with a notice instead of failing |
| A real answer said NA-to-NULL was "not yet implemented" | It retrieved a note written at Step 2, before Step 4 built it | The prompt says later steps and READMEs win over earlier notes; the live answer is now correct |
| Sources were listed even when the answer was "the notes don't cover that" | Search always returns its best matches, even weak ones | Sources are dropped when the model says the notes don't cover the question |
| The keyword search missed "never 0" for a question about "zero" | Full-text search matches words, not meaning | This is what vector search is for: it runs once `EMBED_PROVIDER=gemini` is set |
| The laptop's PostgreSQL printed its whole log on a slow start | `pgserver` shows the log when starting takes over 10 s | Harmless; the server started and the answers ran |

## Step 6: one /ask endpoint with a router

| Problem | Cause | Fix |
| --- | --- | --- |
| A "both" answer invented a reason for NA readings ("sensor offline, maintenance") | The notes search found nothing, and the data summary filled the gap from general knowledge | The summary may only state what the rows show; when the notes don't cover the "why", the answer says so |
| The notes search missed the NA explanation for a two-part question | The numbers part of the question ("which 3 states...") diluted the keyword match | The router also returns `notes_question`, the "why" part alone, and the notes are searched with that |
| A "both" question costs 5 model calls | Route, SQL, summary, notes and combine are separate calls | Each answer reports `llm_calls`; the daily budget of 90 still protects the free plan |
