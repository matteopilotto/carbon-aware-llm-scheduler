"""Decision eval: replay the job queue at every backtest origin and cost each schedule with actuals.

Four schedules per origin, all costed with what really happened:
- plan:   the solver given the Timestral forecast made at that origin
- now:    every job starts at the origin in its home region
- static: the same solver given each region's trailing 7-day mean as a flat line. It can pick a
          cheaper or cleaner country but has no reason to pick an hour, so it shows what moving
          jobs is worth without any forecast
- oracle: the same greedy solver given the actuals as a perfect forecast. It is the best this
          policy could do, not a global optimum
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .config import HORIZON_H, settings
from .db import Database
from .forecast import curves
from .jobs import load as load_jobs
from .scheduler import EGRESS_EUR_PER_GB, check, solve
from .tracing import observe_span


def _actual_curves(db: Database, origin: pd.Timestamp) -> pd.DataFrame:
    o = f"toDateTime('{origin:%Y-%m-%d %H:%M:%S}', 'UTC')"
    df = db.query_df(
        f"SELECT region, metric, ts, value FROM grid_hourly WHERE ts >= {o} AND ts < {o} + INTERVAL {HORIZON_H} HOUR"
    )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    wide = df.pivot_table(index=["region", "ts"], columns="metric", values="value")
    hours = pd.date_range(origin, periods=HORIZON_H, freq="h", tz="UTC")
    frames = []
    for region, g in wide.groupby(level=0):
        g = g.droplevel(0).reindex(hours)
        # Bridge inner gaps of up to 3 hours; drop the region for this origin if more is missing.
        g = g.interpolate(limit=3, limit_direction="forward", limit_area="inside")
        if g.isna().any().any() or not {"price_eur_mwh", "carbon_g_kwh"} <= set(g.columns):
            continue
        out = pd.DataFrame({"region": region, "ts": hours})
        for q in ("q10", "q50", "q90"):
            out[f"price_{q}"] = g["price_eur_mwh"].to_numpy()
            out[f"carbon_{q}"] = g["carbon_g_kwh"].to_numpy()
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _static_curves(db: Database, origin: pd.Timestamp, regions: list[str]) -> pd.DataFrame:
    """Flat curves: every hour equals the region's mean over the 7 days before the origin."""
    o = f"toDateTime('{origin:%Y-%m-%d %H:%M:%S}', 'UTC')"
    means = db.query_df(
        f"SELECT region, metric, avg(value) AS v FROM grid_hourly "
        f"WHERE ts >= {o} - INTERVAL 168 HOUR AND ts < {o} GROUP BY region, metric"
    ).pivot_table(index="region", columns="metric", values="v").dropna()
    hours = pd.date_range(origin, periods=HORIZON_H, freq="h", tz="UTC")
    frames = []
    for region in regions:
        if region not in means.index:
            continue
        out = pd.DataFrame({"region": region, "ts": hours})
        for q in ("q10", "q50", "q90"):
            out[f"price_{q}"] = means.loc[region, "price_eur_mwh"]
            out[f"carbon_{q}"] = means.loc[region, "carbon_g_kwh"]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def _realized(item: dict, job, actual: dict, origin: pd.Timestamp) -> tuple[float, float]:
    """(EUR, kg) of one schedule item under actual prices and carbon intensity."""
    idx = np.array([int((h - origin) / pd.Timedelta(hours=1)) for h in item["hours"]])
    a = actual[item["region"]]
    transfer = 0.0 if item["region"] == job.home_region else float(job.dataset_gb) * EGRESS_EUR_PER_GB
    return (float(a["price"][idx].sum() * job.power_kw / 1000) + transfer,
            float(a["carbon"][idx].sum() * job.power_kw / 1000))


@observe_span("decision_eval.replay", as_type="evaluator")
def replay(db: Database, carbon_price_eur_t: float = 100.0, min_saving_pct: float = 3.0,
           model: str | None = None) -> dict:
    model = model or settings.timestral_model
    jobs = load_jobs(db)
    by_id = {j.job_id: j for j in jobs.itertuples(index=False)}
    origins = db.query_df(
        f"SELECT DISTINCT origin_ts FROM forecasts WHERE kind = 'backtest' AND model = '{model}' ORDER BY origin_ts"
    )["origin_ts"]
    eval_id = f"E-{uuid.uuid4().hex[:8]}"
    rows, skipped, violations = [], 0, 0
    for origin in pd.to_datetime(origins, utc=True):
        fc = curves(db, origin, "backtest", model=model, use_published=False)
        act = _actual_curves(db, origin)
        if fc.empty or act.empty:
            skipped += 1
            continue
        common = sorted(set(fc.region) & set(act.region))
        if not set(jobs.home_region) <= set(common):
            skipped += 1  # a home region has no forecast or no actuals at this origin
            continue
        fc, act = fc[fc.region.isin(common)], act[act.region.isin(common)]
        actual = {r: {"price": g.price_q50.to_numpy(), "carbon": g.carbon_q50.to_numpy()}
                  for r, g in act.groupby("region")}
        plan = solve(fc, jobs, carbon_price_eur_t, min_saving_pct)
        oracle = {i["job_id"]: i for i in solve(act, jobs, carbon_price_eur_t, 0.0)}
        static = {i["job_id"]: i for i in solve(_static_curves(db, origin, common), jobs,
                                                 carbon_price_eur_t, min_saving_pct)}
        violations += len(check(plan, jobs))
        for item in plan:
            job = by_id[item["job_id"]]
            if "unschedulable" in (item["action"], oracle[job.job_id]["action"], static[job.job_id]["action"]):
                continue
            now_item = {"region": job.home_region,
                        "hours": [origin + pd.Timedelta(hours=h) for h in range(int(job.duration_h))]}
            p_cost, p_kg = _realized(item, job, actual, origin)
            n_cost, n_kg = _realized(now_item, job, actual, origin)
            o_cost, o_kg = _realized(oracle[job.job_id], job, actual, origin)
            s_cost, s_kg = _realized(static[job.job_id], job, actual, origin)
            rows.append({"eval_id": eval_id, "evaluated_at": datetime.now(UTC), "origin_ts": origin,
                         "job_id": job.job_id, "action": item["action"], "region": item["region"],
                         "start_ts": item["start_ts"], "plan_cost": p_cost, "plan_kg": p_kg,
                         "now_cost": n_cost, "now_kg": n_kg, "oracle_cost": o_cost, "oracle_kg": o_kg,
                         "static_cost": s_cost, "static_kg": s_kg,
                         "carbon_price_eur_t": carbon_price_eur_t})
    db.insert_df("decision_eval", pd.DataFrame(rows))
    out = summary(db, eval_id)
    out.update({"eval_id": eval_id, "origins_skipped": skipped, "runbook_violations": violations})
    return out


SUMMARY_SQL = """
WITH per_origin AS (
    SELECT origin_ts,
           sum(e.plan_cost) AS p_cost, sum(e.now_cost) AS n_cost, sum(e.oracle_cost) AS o_cost,
           sum(e.plan_kg) AS p_kg, sum(e.now_kg) AS n_kg, sum(e.oracle_kg) AS o_kg,
           sum(e.static_cost) AS s_cost, sum(e.static_kg) AS s_kg,
           sum(e.static_cost + e.carbon_price_eur_t / 1000 * e.static_kg) AS s_obj,
           sum(e.plan_cost + e.carbon_price_eur_t / 1000 * e.plan_kg) AS p_obj,
           sum(e.now_cost + e.carbon_price_eur_t / 1000 * e.now_kg) AS n_obj,
           sum(e.oracle_cost + e.carbon_price_eur_t / 1000 * e.oracle_kg) AS o_obj
    FROM decision_eval AS e WHERE eval_id = '{eval_id}' GROUP BY origin_ts
)
SELECT count() AS origins,
       round(sum(n_cost)) AS now_cost_eur, round(sum(p_cost)) AS plan_cost_eur, round(sum(o_cost)) AS oracle_cost_eur,
       round(sum(n_kg)) AS now_kg, round(sum(p_kg)) AS plan_kg, round(sum(o_kg)) AS oracle_kg,
       round(sum(s_cost)) AS static_cost_eur, round(sum(s_kg)) AS static_kg,
       round(100 * (1 - sum(p_cost) / sum(n_cost)), 1) AS cost_saving_pct,
       round(100 * (1 - sum(p_kg) / sum(n_kg)), 1) AS co2_saving_pct,
       round(100 * (1 - sum(s_cost) / sum(n_cost)), 1) AS static_cost_saving_pct,
       round(100 * (1 - sum(s_kg) / sum(n_kg)), 1) AS static_co2_saving_pct,
       round(100 * (1 - sum(o_cost) / sum(n_cost)), 1) AS oracle_cost_saving_pct,
       round(100 * (1 - sum(o_kg) / sum(n_kg)), 1) AS oracle_co2_saving_pct,
       round(100 * (sum(n_obj) - sum(p_obj)) / (sum(n_obj) - sum(o_obj)), 1) AS pct_of_oracle_gain_captured,
       round(quantile(0.1)(100 * (1 - p_cost / n_cost)), 1) AS cost_saving_pct_p10,
       round(quantile(0.5)(100 * (1 - p_cost / n_cost)), 1) AS cost_saving_pct_p50,
       round(quantile(0.9)(100 * (1 - p_cost / n_cost)), 1) AS cost_saving_pct_p90,
       round(quantile(0.1)(100 * (1 - p_kg / n_kg)), 1) AS co2_saving_pct_p10,
       round(quantile(0.5)(100 * (1 - p_kg / n_kg)), 1) AS co2_saving_pct_p50,
       round(quantile(0.9)(100 * (1 - p_kg / n_kg)), 1) AS co2_saving_pct_p90,
       countIf(p_obj > n_obj) AS days_worse_than_now,
       countIf(p_obj > s_obj) AS days_worse_than_static
FROM per_origin
"""

BY_JOB_SQL = """
SELECT job_id, count() AS origins,
       countIf(action != 'run_now') AS times_shifted,
       round(100 * (1 - sum(plan_cost) / sum(now_cost)), 1) AS cost_saving_pct,
       round(100 * (1 - sum(plan_kg) / sum(now_kg)), 1) AS co2_saving_pct,
       countIf(plan_cost + carbon_price_eur_t / 1000 * plan_kg > now_cost + carbon_price_eur_t / 1000 * now_kg) AS times_worse_than_now
FROM decision_eval WHERE eval_id = '{eval_id}'
GROUP BY job_id ORDER BY job_id
"""


def latest_eval_id(db: Database) -> str:
    df = db.query_df("SELECT argMax(eval_id, evaluated_at) AS e FROM decision_eval")
    return str(df["e"][0]) if len(df) else ""


def summary(db: Database, eval_id: str | None = None) -> dict:
    eval_id = eval_id or latest_eval_id(db)
    if not eval_id:
        return {}
    row = db.query_df(SUMMARY_SQL.format(eval_id=eval_id)).iloc[0]
    return {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}


def by_job(db: Database, eval_id: str | None = None) -> pd.DataFrame:
    return db.query_df(BY_JOB_SQL.format(eval_id=eval_id or latest_eval_id(db)))
