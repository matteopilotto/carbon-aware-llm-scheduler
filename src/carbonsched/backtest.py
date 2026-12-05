"""Rolling-origin backtest. Timestral forecasts are scored against actuals and two naive baselines in SQL."""

from __future__ import annotations

import pandas as pd

from .config import HORIZON_H, METRICS, settings
from .db import Database, to_utc
from .forecast import backtest_forecasts


def default_origins(db: Database, days: int = 56) -> list[pd.Timestamp]:
    """One origin per day at 00:00 UTC, ending where every forecast hour already has an actual."""
    metrics = ", ".join(f"'{m}'" for m in METRICS)
    last = db.query_df(
        f"SELECT min(m) AS last FROM (SELECT max(ts) AS m FROM grid_hourly WHERE metric IN ({metrics}) "
        "GROUP BY region, metric HAVING m > now() - INTERVAL 7 DAY)"
    )["last"][0]
    end = (to_utc(last) + pd.Timedelta(hours=1) - pd.Timedelta(hours=HORIZON_H)).floor("D")
    return [end - pd.Timedelta(days=i) for i in range(days)][::-1]


SCORE_SQL = """
INSERT INTO backtest_scores
SELECT now() AS scored_at, f.model AS model, f.region AS region, f.metric AS metric,
       multiIf(f.step <= 24, '1-24h', f.step <= 48, '25-48h', '49-72h') AS horizon,
       count() AS n,
       avg(abs(a.value - f.q50)) AS mae,
       avg(abs(a.value - n24.value)) AS mae_naive_24h,
       avg(abs(a.value - n168.value)) AS mae_naive_168h,
       2 * sum(  greatest(0.1 * (a.value - f.q10), -0.9 * (a.value - f.q10))
               + greatest(0.5 * (a.value - f.q50), -0.5 * (a.value - f.q50))
               + greatest(0.9 * (a.value - f.q90), -0.1 * (a.value - f.q90))) / (3 * sum(abs(a.value))) AS wql,
       avg(a.value >= f.q10 AND a.value <= f.q90) AS coverage_80
FROM
(
    SELECT *,
           -- same hour on the last day seen before the origin
           ts - toIntervalHour(24 * intDiv(step + 23, 24)) AS ts_n24,
           ts - toIntervalHour(168) AS ts_n168
    FROM forecasts FINAL
    WHERE kind = 'backtest' AND model = '{model}'
) AS f
INNER JOIN grid_hourly AS a    ON a.region = f.region    AND a.metric = f.metric    AND a.ts = f.ts
INNER JOIN grid_hourly AS n24  ON n24.region = f.region  AND n24.metric = f.metric  AND n24.ts = f.ts_n24
INNER JOIN grid_hourly AS n168 ON n168.region = f.region AND n168.metric = f.metric AND n168.ts = f.ts_n168
GROUP BY model, region, metric, horizon
"""

SUMMARY_SQL = """
SELECT metric, horizon, count() AS series, sum(s.n) AS points,
       round(sum(s.mae * s.n) / sum(s.n), 2) AS mae_timestral,
       round(sum(s.mae_naive_24h * s.n) / sum(s.n), 2) AS mae_naive_24h,
       round(sum(s.mae_naive_168h * s.n) / sum(s.n), 2) AS mae_naive_168h,
       round(100 * (1 - sum(s.mae * s.n) / sum(s.mae_naive_24h * s.n)), 1) AS pct_better_than_naive_24h,
       round(100 * (1 - sum(s.mae * s.n) / sum(s.mae_naive_168h * s.n)), 1) AS pct_better_than_naive_168h,
       countIf(s.mae < least(s.mae_naive_24h, s.mae_naive_168h)) AS series_beating_both,
       round(sum(s.coverage_80 * s.n) / sum(s.n), 3) AS coverage_80
FROM backtest_scores AS s
WHERE model = '{model}' AND scored_at = (SELECT max(scored_at) FROM backtest_scores WHERE model = '{model}')
GROUP BY metric, horizon
ORDER BY metric, horizon
"""

WINDOW_SQL = """
SELECT min(origin_ts) AS first_origin, max(origin_ts) AS last_origin, uniqExact(origin_ts) AS origins,
       uniqExact(region, metric) AS series, count() AS forecast_points
FROM forecasts FINAL WHERE kind = 'backtest' AND model = '{model}'
"""


def score(db: Database, model: str | None = None) -> pd.DataFrame:
    model = model or settings.timestral_model
    db.command(SCORE_SQL.format(model=model))
    return summary(db, model)


def summary(db: Database, model: str | None = None) -> pd.DataFrame:
    return db.query_df(SUMMARY_SQL.format(model=model or settings.timestral_model))


def window(db: Database, model: str | None = None) -> dict:
    row = db.query_df(WINDOW_SQL.format(model=model or settings.timestral_model)).iloc[0]
    return {k: (v.isoformat() if hasattr(v, "isoformat") else int(v)) for k, v in row.items()}


def run(db: Database, days: int = 56, model: str | None = None) -> pd.DataFrame:
    backtest_forecasts(db, origins=default_origins(db, days), model=model)
    return score(db, model)
