"""Load day-ahead prices and carbon intensity from Energy-Charts into ClickHouse.

Source: https://api.energy-charts.info (Fraunhofer ISE, CC BY 4.0). The API rate-limits,
so calls are spaced, 429s honour Retry-After, and responses are cached on disk.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, date, datetime

import httpx
import pandas as pd
from rich.console import Console

from .config import settings
from .db import Database
from .regions import REGIONS, Region

API = "https://api.energy-charts.info"
console = Console()


def _fetch(client: httpx.Client, endpoint: str, params: dict, cache_key: str, fresh_for_s: float) -> dict | None:
    cache = settings.cache_dir / "energy_charts" / f"{cache_key}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < fresh_for_s:
        return json.loads(cache.read_text())
    server_errors = 0
    for attempt in range(8):
        try:
            resp = client.get(f"{API}/{endpoint}", params=params)
        except httpx.TransportError:
            time.sleep(3 * (attempt + 1))
            continue
        if resp.status_code == 429:
            time.sleep(float(resp.headers.get("retry-after", 8)) + 1)
            continue
        if resp.status_code in (400, 404, 422):
            return None  # zone or country not served
        if resp.status_code >= 500:
            server_errors += 1
            if server_errors >= 3:
                return None  # the source is broken for this range; the caller reports zero rows
            time.sleep(3 * server_errors)
            continue
        resp.raise_for_status()
        data = resp.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        time.sleep(1.0)
        return data
    return None


def _frame(region: str, metric: str, data: dict | None, field: str) -> pd.DataFrame:
    if not data or not data.get("unix_seconds") or not data.get(field):
        return pd.DataFrame()
    df = pd.DataFrame({"ts": pd.to_datetime(data["unix_seconds"], unit="s", utc=True), "value": data[field]})
    df = df.dropna(subset=["value"])
    df["region"], df["metric"], df["source"] = region, metric, "energy-charts"
    return df[["region", "metric", "ts", "value", "source"]]


def ingest(db: Database, start_year: int = 2025, regions: list[Region] | None = None) -> pd.DataFrame:
    """Fetch every region and metric from start_year to today, then rebuild grid_hourly."""
    today = datetime.now(UTC).date()
    report = []
    with httpx.Client(timeout=120, headers={"User-Agent": "carbon-aware-llm-scheduler/0.1"}) as client:
        for region in regions or REGIONS:
            for metric, endpoint, key, value, field in (
                ("price_eur_mwh", "price", "bzn", region.bidding_zone, "price"),
                ("carbon_g_kwh", "co2eq", "country", region.country, "co2eq"),
            ):
                rows = 0
                for year in range(start_year, today.year + 1):
                    end = min(date(year, 12, 31), today + pd.Timedelta(days=2))
                    params = {key: value, "start": f"{year}-01-01", "end": end.isoformat()}
                    # Past years never change; the current year is refetched after an hour.
                    fresh = 3600 if year == today.year else 10 * 365 * 86400
                    data = _fetch(client, endpoint, params, f"{endpoint}_{value}_{year}", fresh)
                    df = _frame(region.code, metric, data, field)
                    db.insert_df("grid_raw", df)
                    rows += len(df)
                console.print(f"  {region.code:>3} {metric:<14} {rows:>7} rows")
                report.append({"region": region.code, "metric": metric, "rows": rows})
    rebuild_hourly(db)
    return pd.DataFrame(report)


def rebuild_hourly(db: Database) -> None:
    """Resample to hourly means in SQL. Sources switch from hourly to 15-minute steps mid-series."""
    db.command("TRUNCATE TABLE grid_hourly")
    db.command(
        """
        INSERT INTO grid_hourly
        SELECT region, metric, hour, avg(v)
        FROM (SELECT region, metric, toStartOfHour(ts) AS hour, assumeNotNull(value) AS v
              FROM grid_raw FINAL WHERE value IS NOT NULL)
        GROUP BY region, metric, hour
        """
    )


COVERAGE_SQL = """
SELECT region, metric,
       min(ts) AS first_ts, max(ts) AS last_ts, count() AS hours,
       dateDiff('hour', min(ts), max(ts)) + 1 - count() AS missing_hours,
       round(avg(value), 1) AS mean, round(min(value), 1) AS min, round(max(value), 1) AS max
FROM grid_hourly
GROUP BY region, metric
ORDER BY region, metric
"""
