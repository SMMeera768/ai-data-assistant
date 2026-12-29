"""Shapes of the API's responses. FastAPI checks every response against these
and publishes them in the docs at /docs."""

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, Field

UNIT_NOTE = "Units come from the source and are unverified; they may be AQI sub-indices, not concentrations."


class Health(BaseModel):
    status: str
    database: str
    latest_observed_at: datetime | None


class Station(BaseModel):
    station_id: int
    station_name: str
    city: str
    state: str
    latitude: Decimal | None
    longitude: Decimal | None


class StationPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[Station]


class Reading(BaseModel):
    pollutant: str
    unit: str
    observed_at: datetime
    min_value: Decimal | None
    max_value: Decimal | None
    avg_value: Decimal | None = Field(description="NULL when the source said NA")


class StationLatest(BaseModel):
    station: Station
    unit_note: str = UNIT_NOTE
    readings: list[Reading]


class CityHour(BaseModel):
    observed_at: datetime
    readings: int
    readings_with_value: int
    mean_avg_value: Decimal | None
    highest_max_value: Decimal | None


class CityTrend(BaseModel):
    city: str
    pollutant: str
    unit_note: str = UNIT_NOTE
    hours: list[CityHour]


class AskBody(BaseModel):
    question: str = Field(
        min_length=3, max_length=500, examples=["Which 5 stations had the highest PM2.5 in the latest hour?"]
    )


class QueryAnswer(BaseModel):
    question: str
    sql: str | None = Field(description="The checked SQL that ran; null if the question can't be answered")
    explanation: str
    columns: list[str]
    rows: list[list]
    row_count: int
    attempts: int = Field(description="1, or 2 if the first SQL was rejected and the model fixed it")
    limit_added: bool
    unit_note: str = UNIT_NOTE


class DocSource(BaseModel):
    n: int = Field(description="The number the answer cites, as [n]")
    source: str
    heading: str
    found_by: list[str] = Field(description="keyword, vector, or both")
    excerpt: str


class DocAnswerOut(BaseModel):
    question: str
    answer: str
    sources: list[DocSource]


class AssistantAnswer(BaseModel):
    question: str
    route: str = Field(description="data, notes, both or other")
    reason: str
    answer: str
    sql: str | None = None
    columns: list[str] = []
    rows: list[list] = []
    sources: list[DocSource] = []
    llm_calls: int = Field(description="Model calls this answer used (free tier: about 100 a day)")
    unit_note: str = UNIT_NOTE
