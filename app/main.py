"""A read-only HTTP API over the Project 1 air-quality database.

Steps 1-5: read-only endpoints, API keys, rate limits, questions answered with checked SQL,
and questions about the project answered from its notes (RAG).

Run:  uvicorn app.main:app --reload    then open http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from psycopg_pool import ConnectionPool

from app.assistant import ask as ask_assistant
from app.auth import Caller, RateLimiter, find_caller, retry_after_header
from app.config import load_settings
from app.db import open_pool
from app.embeddings import embedder_from_env
from app.llm import LLMError, client_from_env
from app.models import (
    AskBody,
    AssistantAnswer,
    CityTrend,
    DocAnswerOut,
    DocSource,
    Health,
    QueryAnswer,
    Station,
    StationLatest,
    StationPage,
)
from app.rag import DocsFailed, answer_from_docs
from app.text_to_sql import QueryFailed
from app.text_to_sql import answer as answer_question

POLLUTANTS = {"PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at start-up and once at shut-down, not per request.
    pool = open_pool(load_settings())
    app.state.pool = pool
    app.state.limiter = RateLimiter()
    app.state.llm = client_from_env()
    app.state.embedder = embedder_from_env()
    yield
    pool.close()


app = FastAPI(
    title="AI Data Assistant API",
    version="0.6.0",
    summary="Read-only access to India's hourly air-quality readings (CPCB via data.gov.in).",
    lifespan=lifespan,
)


def get_pool(request: Request) -> ConnectionPool:
    return request.app.state.pool


Pool = Annotated[ConnectionPool, Depends(get_pool)]

# auto_error=False: a missing key reaches require_key, which answers with one 401 message.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(
    request: Request, pool: Pool, key: Annotated[str | None, Security(api_key_header)]
) -> Caller:
    with pool.connection() as conn:
        caller = find_caller(conn, key)
    if caller is None:
        # Same answer for missing, wrong and revoked keys: no hint about which.
        raise HTTPException(
            status_code=401, detail="Missing or invalid API key.", headers={"WWW-Authenticate": "API-Key"}
        )
    wait = request.app.state.limiter.check(caller.key_id, caller.requests_per_minute)
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit is {caller.requests_per_minute} requests a minute.",
            headers={"Retry-After": retry_after_header(wait)},
        )
    return caller


# Every route on this router needs a valid key; /health stays open for uptime checks.
api = APIRouter(dependencies=[Depends(require_key)])


@app.exception_handler(psycopg.errors.QueryCanceled)
def query_timeout(request: Request, exc: psycopg.errors.QueryCanceled):
    return JSONResponse(status_code=504, content={"detail": "The query took too long and was stopped."})


@app.exception_handler(psycopg.OperationalError)
def database_down(request: Request, exc: psycopg.OperationalError):
    # Never echo exc: connection errors can include the host and user name.
    return JSONResponse(status_code=503, content={"detail": "The database is not reachable."})


@app.get("/health", response_model=Health)
def health(pool: Pool):
    with pool.connection() as conn:
        row = conn.execute("SELECT MAX(observed_at) AS latest FROM fact_reading").fetchone()
    return Health(status="ok", database="ok", latest_observed_at=row["latest"])


@api.get("/stations", response_model=StationPage)
def list_stations(
    pool: Pool,
    city: str | None = None,
    state: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    # Filters are passed as parameters (%s), never pasted into the SQL text.
    where = (
        "WHERE (%(city)s::text IS NULL OR city ILIKE %(city)s) "
        "AND (%(state)s::text IS NULL OR state ILIKE %(state)s)"
    )
    params = {"city": city, "state": state, "limit": limit, "offset": offset}
    with pool.connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM dim_station {where}", params).fetchone()["n"]
        rows = conn.execute(
            "SELECT station_id, station_name, city, state, latitude, longitude "
            f"FROM dim_station {where} ORDER BY state, city, station_name "
            "LIMIT %(limit)s OFFSET %(offset)s",
            params,
        ).fetchall()
    return StationPage(total=total, limit=limit, offset=offset, items=rows)


@api.get("/stations/{station_id}/latest", response_model=StationLatest)
def station_latest(station_id: int, pool: Pool):
    with pool.connection() as conn:
        station = conn.execute(
            "SELECT station_id, station_name, city, state, latitude, longitude "
            "FROM dim_station WHERE station_id = %s",
            (station_id,),
        ).fetchone()
        if station is None:
            raise HTTPException(status_code=404, detail=f"No station with id {station_id}.")
        readings = conn.execute(
            "SELECT pollutant, unit, observed_at, min_value, max_value, avg_value "
            "FROM v_latest_reading WHERE station_id = %s ORDER BY pollutant",
            (station_id,),
        ).fetchall()
    return StationLatest(station=Station(**station), readings=readings)


@api.get("/cities/{city}/trend", response_model=CityTrend)
def city_trend(
    city: str,
    pool: Pool,
    pollutant: str = "NO2",
    hours: Annotated[int, Query(ge=1, le=168)] = 24,
):
    pollutant = pollutant.upper()
    if pollutant not in POLLUTANTS:
        raise HTTPException(status_code=422, detail=f"pollutant must be one of {sorted(POLLUTANTS)}")
    with pool.connection() as conn:
        known = conn.execute("SELECT 1 FROM dim_station WHERE city ILIKE %s LIMIT 1", (city,)).fetchone()
        if known is None:
            raise HTTPException(status_code=404, detail=f"No stations in a city called {city!r}.")
        rows = conn.execute(
            "SELECT observed_at, readings, readings_with_value, mean_avg_value, highest_max_value "
            "FROM v_city_hourly WHERE city ILIKE %s AND pollutant = %s "
            "AND observed_at > (SELECT MAX(observed_at) FROM fact_reading) - make_interval(hours => %s) "
            "ORDER BY observed_at",
            (city, pollutant, hours),
        ).fetchall()
    return CityTrend(city=city, pollutant=pollutant, hours=rows)


@api.post("/query", response_model=QueryAnswer)
def query(body: AskBody, request: Request, pool: Pool):
    """Ask a question in English. The LLM writes SQL, the SQL is checked, then run read-only."""
    with pool.connection() as conn:
        try:
            result = answer_question(body.question, request.app.state.llm, conn)
        except QueryFailed as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return QueryAnswer(
        question=result.question,
        sql=result.sql,
        explanation=result.explanation,
        columns=result.columns,
        rows=result.rows,
        row_count=len(result.rows),
        attempts=result.attempts,
        limit_added=result.limit_added,
    )


@api.post("/explain", response_model=DocAnswerOut)
def explain(body: AskBody, request: Request, pool: Pool):
    """Ask about the project itself (data source, units, problems, design). Answers come only
    from the project notes, with numbered sources."""
    with pool.connection() as conn:
        try:
            result = answer_from_docs(body.question, request.app.state.llm, conn, request.app.state.embedder)
        except DocsFailed as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
    return DocAnswerOut(
        question=result.question,
        answer=result.answer,
        sources=[
            DocSource(n=i, source=h.source, heading=h.heading, found_by=h.found_by, excerpt=h.content[:300])
            for i, h in enumerate(result.sources, start=1)
        ],
    )


@api.post("/ask", response_model=AssistantAnswer)
def ask(body: AskBody, request: Request, pool: Pool):
    """Ask anything. A router sends the question to the data (SQL), the notes (RAG), or both,
    and the reply says which, with the SQL, rows and sources it used."""
    with pool.connection() as conn:
        try:
            reply = ask_assistant(body.question, request.app.state.llm, conn, request.app.state.embedder)
        except QueryFailed as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AssistantAnswer(
        question=reply.question,
        route=reply.route,
        reason=reply.reason,
        answer=reply.answer,
        sql=reply.sql,
        columns=reply.columns,
        rows=reply.rows,
        sources=[
            DocSource(n=i, source=h.source, heading=h.heading, found_by=h.found_by, excerpt=h.content[:300])
            for i, h in enumerate(reply.sources, start=1)
        ],
        llm_calls=reply.calls,
    )


app.include_router(api)
