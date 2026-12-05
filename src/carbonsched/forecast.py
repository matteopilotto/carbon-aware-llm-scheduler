"""Build contexts from ClickHouse, call Timestral, store every forecast."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pandas as pd

from . import timestral
from .config import CONTEXT_H, HORIZON_H, settings
from .db import Database
from .tracing import observe_span


def _hourly(db: Database, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Wide frame indexed by hour, one column per (region, metric); NaN where an hour is missing."""
    df = db.query_df(
        f"""
        SELECT region, metric, ts, value FROM grid_hourly
        WHERE ts >= toDateTime('{start:%Y-%m-%d %H:%M:%S}', 'UTC') AND ts < toDateTime('{end:%Y-%m-%d %H:%M:%S}', 'UTC')
        """
    )
    if df.empty:
        return pd.DataFrame()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    wide = df.pivot_table(index="ts", columns=["region", "metric"], values="value")
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="h", tz="UTC"))


def _values(col: pd.Series) -> list[float | None]:
    return [None if pd.isna(v) else float(v) for v in col]


def _rows(results, keys, starts, origin, kind, run_id, made_at, model, context_len, keep_until=None):
    frames = []
    for res, (region, metric), start in zip(results, keys, starts):
        q = res["quantiles"]
        ts = pd.date_range(start, periods=len(q["0.5"]), freq="h", tz="UTC")
        f = pd.DataFrame({"ts": ts, "q10": q["0.1"], "q50": q["0.5"], "q90": q["0.9"]})
        f = f[f.ts >= origin]
        if keep_until is not None:
            f = f[f.ts < keep_until]
        f["step"] = ((f.ts - origin) / pd.Timedelta(hours=1)).astype(int) + 1
        f["region"], f["metric"] = region, metric
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    # Quantiles are forecast independently and can cross by a hair; store them ordered.
    out[["q10", "q50", "q90"]] = out[["q10", "q50", "q90"]].apply(sorted, axis=1, result_type="expand")
    out["kind"], out["run_id"], out["made_at"], out["origin_ts"] = kind, run_id, made_at, origin
    out["model"], out["context_len"] = model, context_len
    return out


@observe_span("timestral.backtest_forecasts", as_type="tool")
def backtest_forecasts(db: Database, origins: list[pd.Timestamp], model: str | None = None) -> dict:
    """For each origin, forecast HORIZON_H hours from data strictly before the origin."""
    model = model or settings.timestral_model
    run_id = f"bt-{uuid.uuid4().hex[:10]}"
    wide = _hourly(db, min(origins) - pd.Timedelta(hours=CONTEXT_H), max(origins))
    total = 0
    for origin in origins:
        ctx = wide[(wide.index >= origin - pd.Timedelta(hours=CONTEXT_H)) & (wide.index < origin)]
        # A series needs a mostly complete context that reaches the origin.
        keys = [c for c in ctx.columns if ctx[c].notna().mean() > 0.9 and ctx[c].tail(6).notna().any()]
        if not keys:
            continue
        series = [{"id": f"{r}|{m}", "values": _values(ctx[(r, m)])} for r, m in keys]
        results, usage = timestral.forecast(series, HORIZON_H, model=model)
        rows = _rows(results, keys, [origin] * len(keys), origin, "backtest", run_id,
                     datetime.now(UTC), usage["model"], len(ctx))
        db.insert_df("forecasts", rows)
        total += len(rows)
    return {"run_id": run_id, "origins": len(origins), "rows": total, "model": model}


@observe_span("timestral.live_forecast", as_type="tool")
def live_forecast(db: Database, now: pd.Timestamp | None = None, model: str | None = None,
                  regions: list[str] | None = None) -> dict:
    """Forecast the next HORIZON_H hours from 'now'.

    Each series is forecast from its own last observation, so a feed that lags by a few hours
    still gets a forecast, and day-ahead prices already published stay in the context.
    """
    model = model or settings.timestral_model
    origin = (now or pd.Timestamp.now(tz="UTC")).floor("h")
    end = origin + pd.Timedelta(hours=HORIZON_H)
    wide = _hourly(db, origin - pd.Timedelta(hours=CONTEXT_H), end)
    if wide.empty:
        raise RuntimeError("No grid data around the forecast origin. Run `carbonsched ingest` first.")
    keys, starts, series, skipped = [], [], [], []
    for col in wide.columns:
        if regions and col[0] not in regions:
            continue
        last = wide[col].last_valid_index()
        lag_h = (origin - last) / pd.Timedelta(hours=1) if last is not None else 1e9
        if lag_h > 48:
            skipped.append(f"{col[0]}|{col[1]}")
            continue
        ctx = wide[col].loc[:last].tail(CONTEXT_H)
        keys.append(col)
        starts.append(last + pd.Timedelta(hours=1))
        series.append({"id": f"{col[0]}|{col[1]}", "values": _values(ctx)})
    if not series:
        raise RuntimeError("Every series is more than 48 hours stale. Run `carbonsched ingest`.")
    horizon = int(max((end - s) / pd.Timedelta(hours=1) for s in starts))
    run_id = f"live-{uuid.uuid4().hex[:10]}"
    results, usage = timestral.forecast(series, max(horizon, 1), model=model)
    rows = _rows(results, keys, starts, origin, "live", run_id, datetime.now(UTC), usage["model"],
                 CONTEXT_H, keep_until=end)
    db.insert_df("forecasts", rows)
    return {"run_id": run_id, "origin_ts": origin.isoformat(), "series": len(series), "rows": len(rows),
            "model": usage["model"], "skipped_stale": skipped, "timestral_latency_ms": usage["latency_ms"]}


def curves(db: Database, origin: pd.Timestamp, kind: str, run_id: str | None = None,
           model: str | None = None, use_published: bool = True) -> pd.DataFrame:
    """Price and carbon quantiles per region and hour for one origin, ready for the solver.

    With use_published, hours whose value is already in grid_hourly (day-ahead prices for
    tomorrow) replace the forecast: all three quantiles become the published number.
    Backtests pass use_published=False so nothing after the origin leaks in.
    """
    o = f"toDateTime('{origin:%Y-%m-%d %H:%M:%S}', 'UTC')"
    where = f"kind = '{kind}' AND origin_ts = {o}"
    if run_id:
        where += f" AND run_id = '{run_id}'"
    if model:
        where += f" AND model = '{model}'"
    published = f"""
        UNION ALL
        SELECT region, metric, ts, value AS q10, value AS q50, value AS q90, 1 AS is_known
        FROM grid_hourly WHERE ts >= {o} AND ts < {o} + INTERVAL {HORIZON_H} HOUR
    """ if use_published else ""
    df = db.query_df(
        f"""
        SELECT region, metric, ts,
               argMax(f.q10, is_known) AS q10, argMax(f.q50, is_known) AS q50, argMax(f.q90, is_known) AS q90,
               max(is_known) AS known
        FROM (
            SELECT region, metric, ts, q10, q50, q90, 0 AS is_known FROM forecasts FINAL WHERE {where}
            {published}
        ) AS f
        GROUP BY region, metric, ts
        """
    )
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    wide = df.pivot_table(index=["region", "ts"], columns="metric", values=["q10", "q50", "q90", "known"])
    wide.columns = [f"{m.split('_')[0]}_{q}" for q, m in wide.columns]
    wide = wide.dropna(subset=["price_q50", "carbon_q50"]).reset_index()
    # Keep only regions that cover the whole window.
    full = wide.groupby("region").ts.count()
    return wide[wide.region.isin(full[full == full.max()].index)].sort_values(["region", "ts"]).reset_index(drop=True)


def sql_forecast(db: Database, region: str, metric: str, context_h: int = 336, horizon: int = HORIZON_H) -> dict:
    """Forecast one series without the data leaving ClickHouse: SQL builds the history, ClickHouse's
    url() calls Timestral's CSV endpoint, and the same statement inserts the result into `forecasts`.

    url() needs a constant address, so this takes two statements. The API key is part of the second
    statement and so reaches the server's query log; on a shared server use a named collection instead.
    """
    if not (region.isalpha() and metric in ("price_eur_mwh", "carbon_g_kwh")):
        raise ValueError("Unknown region or metric")
    head = db.query_df(
        f"""
        SELECT arrayStringConcat(arrayMap(x -> toString(round(x.2, 3)), arraySort(groupArray((ts, value)))), ',') AS history,
               max(ts) + INTERVAL 1 HOUR AS origin, count() AS n
        FROM (SELECT ts, value FROM grid_hourly WHERE region = '{region}' AND metric = '{metric}'
              ORDER BY ts DESC LIMIT {int(context_h)})
        """
    )
    history, n = head["history"][0], int(head["n"][0])
    if n == 0:
        raise RuntimeError(f"No data for {region} {metric}")
    origin = pd.Timestamp(head["origin"][0])
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    run_id = f"sql-{uuid.uuid4().hex[:10]}"
    model = settings.timestral_model
    url = f"{settings.timestral_url}/v1/forecast.csv?horizon={int(horizon)}&model={model}&values={history}"
    db.command(
        f"""
        INSERT INTO forecasts (kind, run_id, made_at, origin_ts, region, metric, ts, step, q10, q50, q90, model, context_len)
        SELECT 'sql', '{run_id}', now(), toDateTime('{origin:%Y-%m-%d %H:%M:%S}', 'UTC'), '{region}', '{metric}',
               toDateTime('{origin:%Y-%m-%d %H:%M:%S}', 'UTC') + toIntervalHour(step - 1), step,
               least(q10, q50), q50, greatest(q50, q90), '{model}', {n}
        FROM url('{url}', 'CSVWithNames', 'step UInt16, q10 Float64, q50 Float64, q90 Float64',
                 headers('Authorization' = 'Bearer {settings.timestral_api_key}'))
        """
    )
    rows = db.query_df(
        f"SELECT ts, round(q10, 1) AS q10, round(q50, 1) AS q50, round(q90, 1) AS q90 "
        f"FROM forecasts WHERE run_id = '{run_id}' ORDER BY ts LIMIT 6"
    )
    return {"run_id": run_id, "origin_ts": origin.isoformat(), "context_points": n, "model": model, "first_rows": rows}
