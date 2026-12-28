"""Settings read from environment variables (and a local .env file).

The API connects as the read-only role aqi_reader, never as the owner aqi_user.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo


@dataclass(frozen=True)
class Settings:
    host: str
    port: str
    dbname: str
    user: str
    password: str
    statement_timeout_ms: int = 5000
    pool_max: int = 5

    def conninfo(self) -> str:
        # make_conninfo escapes spaces and quotes, so an unusual password is safe.
        return make_conninfo(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
            application_name="ai-data-assistant",
            # Two locks on top of the role's own settings: no writes, no long queries.
            options=f"-c default_transaction_read_only=on -c statement_timeout={self.statement_timeout_ms}",
        )


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ.get("AQI_READER_USER", "aqi_reader"),
        password=os.environ["AQI_READER_PASSWORD"],
        statement_timeout_ms=int(os.environ.get("STATEMENT_TIMEOUT_MS", "5000")),
    )
