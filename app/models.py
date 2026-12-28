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
