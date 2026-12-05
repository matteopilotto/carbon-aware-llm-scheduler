"""One small ClickHouse interface with two backends.

- CLICKHOUSE_HOST set: a ClickHouse server or ClickHouse Cloud, through clickhouse-connect.
- otherwise: chdb, the ClickHouse engine embedded in the Python process, stored in .local/chdb.

Both run the same SQL, so everything in this project is written once.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import ROOT, settings


class Database:
    def __init__(self) -> None:
        self.database = settings.ch_database
        if settings.ch_host:
            import clickhouse_connect

            self.backend = "server"
            bootstrap = clickhouse_connect.get_client(
                host=settings.ch_host, port=settings.ch_port, username=settings.ch_user,
                password=settings.ch_password, secure=settings.ch_secure,
            )
            bootstrap.command(f"CREATE DATABASE IF NOT EXISTS {self.database}")
            bootstrap.close()
            self._client = clickhouse_connect.get_client(
                host=settings.ch_host, port=settings.ch_port, username=settings.ch_user,
                password=settings.ch_password, secure=settings.ch_secure, database=self.database,
                autogenerate_session_id=False,  # no server session, so a UI can run queries concurrently
            )
        else:
            from chdb import session

            self.backend = "chdb"
            path = settings.local_dir / "chdb"
            path.mkdir(parents=True, exist_ok=True)
            self._session = session.Session(str(path))
            self._session.query(f"CREATE DATABASE IF NOT EXISTS {self.database} ENGINE = Atomic")
            self._session.query(f"USE {self.database}")

    def command(self, sql: str) -> None:
        if self.backend == "server":
            self._client.command(sql)
        else:
            self._session.query(sql)

    def query_df(self, sql: str) -> pd.DataFrame:
        if self.backend == "server":
            return self._client.query_df(sql)
        return self._session.query(sql, "DataFrame")

    def insert_df(self, table: str, df: pd.DataFrame) -> None:
        """Insert by column name; columns missing from df take their table default."""
        if df.empty:
            return
        if self.backend == "server":
            self._client.insert_df(table, df, column_names=list(df.columns))
        else:
            cols = ", ".join(df.columns)
            import pyarrow as pa

            # Arrow keeps list columns typed, which chdb needs for Array(...) targets.
            chdb_frame = pa.Table.from_pandas(df, preserve_index=False)  # noqa: F841  (read by name below)
            self._session.query(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM Python(chdb_frame)")

    def init_schema(self) -> None:
        text = Path(ROOT / "sql" / "schema.sql").read_text()
        for stmt in re.split(r"^\s*;\s*$", text, flags=re.MULTILINE):
            body = "\n".join(l for l in stmt.splitlines() if not l.strip().startswith("--")).strip()
            if body:
                self.command(body)
        self._migrate_forecasts_key()
        from .regions import REGIONS

        self.command("TRUNCATE TABLE regions")
        self.insert_df("regions", pd.DataFrame(
            [{"region": r.code, "country": r.country, "bidding_zone": r.bidding_zone, "gpus": r.gpus} for r in REGIONS]))


    def _migrate_forecasts_key(self) -> None:
        """Older databases keyed `forecasts` without run_id, so a new run replaced the previous one's rows."""
        key = self.query_df(
            f"SELECT sorting_key FROM system.tables WHERE database = '{self.database}' AND name = 'forecasts'")
        if not len(key) or "run_id" in str(key["sorting_key"][0]):
            return
        self.command("DROP TABLE IF EXISTS forecasts_old")
        self.command("RENAME TABLE forecasts TO forecasts_old")
        self.init_schema_table("forecasts")
        self.command("INSERT INTO forecasts SELECT * FROM forecasts_old FINAL")
        self.command("DROP TABLE forecasts_old")

    def init_schema_table(self, name: str) -> None:
        text = Path(ROOT / "sql" / "schema.sql").read_text()
        for stmt in re.split(r"^\s*;\s*$", text, flags=re.MULTILINE):
            body = "\n".join(line for line in stmt.splitlines() if not line.strip().startswith("--")).strip()
            if re.match(rf"CREATE TABLE IF NOT EXISTS {name}\b", body):
                self.command(body)


@lru_cache(maxsize=1)
def get_db() -> Database:
    db = Database()
    db.init_schema()
    return db


_READ_ONLY = re.compile(r"^\s*(select|with|show|describe|desc|explain)\b", re.IGNORECASE)
_FORBIDDEN = re.compile(
    r"\b(insert|alter|drop|truncate|delete|update|create|rename|attach|detach|grant|revoke|system|optimize|kill)\b"
    r"|\b(url|file|s3|remote|remoteSecure|executable|mysql|postgresql|jdbc|odbc|hdfs|azureBlobStorage)\s*\(",
    re.IGNORECASE,
)


def guard_read_only(sql: str) -> str:
    """Reject anything but a single read-only statement. Used for SQL written by an agent."""
    stripped = sql.strip().rstrip(";")
    if ";" in stripped:
        raise ValueError("Only one statement is allowed.")
    if not _READ_ONLY.match(stripped) or _FORBIDDEN.search(stripped):
        raise ValueError("Only read-only SELECT statements over local tables are allowed.")
    return stripped


def to_utc(value) -> pd.Timestamp:
    """A UTC timestamp from whatever the driver returned (naive values are taken as UTC)."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
