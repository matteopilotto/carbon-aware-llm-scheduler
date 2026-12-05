"""Decision eval: replay the job queue at every backtest origin and cost each schedule with actuals.

Three schedules per origin, all costed with what really happened:
- plan:   the solver given the Timestral forecast made at that origin
- now:    every job starts at the origin in its home region
- oracle: the same solver given the actuals as a perfect forecast (the best the policy could do)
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
        # Bridge gaps of up to 3 hours; drop the region for this origin if more is missing.
        g = g.interpolate(limit=3, limit_direction="both")
        if g.isna().any().any() or not {"price_eur_mwh", "carbon_g_kwh"} <= set(g.columns):
            continue
        out = pd.DataFrame({"region": region, "ts": hours})
        for q in ("q10", "q50", "q90"):
            out[f"price_{q}"] = g["price_eur_mwh"].to_numpy()
            out[f"carbon_{q}"] = g["carbon_g_kwh"].to_numpy()
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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
        violations += len(check(plan, jobs))
        for item in plan:
            job = by_id[item["job_id"]]
            if item["action"] == "unschedulable" or oracle[job.job_id]["action"] == "unschedulable":
                continue
            now_item = {"region": job.home_region,
                        "hours": [origin + pd.Timedelta(hours=h) for h in range(int(job.duration_h))]}
            p_cost, p_kg = _realized(item, job, actual, origin)
            n_cost, n_kg = _realized(now_item, job, actual, origin)
            o_cost, o_kg = _realized(oracle[job.job_id], job, actual, origin)
            rows.append({"eval_id": eval_id, "evaluated_at": datetime.now(UTC), "origin_ts": origin,
                         "job_id": job.job_id, "action": item["action"], "region": item["region"],
                         "start_ts": item["start_ts"], "plan_cost": p_cost, "plan_kg": p_kg,
                         "now_cost": n_cost, "now_kg": n_kg, "oracle_cost": o_cost, "oracle_kg": o_kg,
                         "carbon_price_eur_t": carbon_price_eur_t})
    db.insert_df("decision_eval", pd.DataFrame(rows))
    out = summary(db, eval_id)
    out.update({"eval_id": eval_id, "origins_skipped": skipped, "runbook_violations": violations})
    return out


SUMMARY_SQL = """
WITH per_origin AS (
    SELECT origin_ts,
           sum(plan_cost) AS plan_cost, sum(now_cost) AS now_cost, sum(oracle_cost) AS oracle_cost,
           sum(plan_kg) AS plan_kg, sum(now_kg) AS now_kg, sum(oracle_kg) AS oracle_kg,
           sum(plan_cost + carbon_price_eur_t / 1000 * plan_kg) AS plan_obj,
           sum(now_cost + carbon_price_eur_t / 1000 * now_kg) AS now_obj,
           sum(oracle_cost + carbon_price_eur_t / 1000 * oracle_kg) AS oracle_obj
    FROM decision_eval WHERE eval_id = '{eval_id}' GROUP BY origin_ts
)
SELECT count() AS origins,
       round(sum(now_cost)) AS now_cost_eur, round(sum(plan_cost)) AS plan_cost_eur, round(sum(oracle_cost)) AS oracle_cost_eur,
       round(sum(now_kg)) AS now_kg, round(sum(plan_kg)) AS plan_kg, round(sum(oracle_kg)) AS oracle_kg,
       round(100 * (1 - sum(plan_cost) / sum(now_cost)), 1) AS cost_saving_pct,
       round(100 * (1 - sum(plan_kg) / sum(now_kg)), 1) AS co2_saving_pct,
       round(100 * (1 - sum(oracle_cost) / sum(now_cost)), 1) AS oracle_cost_saving_pct,
       round(100 * (1 - sum(oracle_kg) / sum(now_kg)), 1) AS oracle_co2_saving_pct,
       round(100 * (sum(now_obj) - sum(plan_obj)) / (sum(now_obj) - sum(oracle_obj)), 1) AS pct_of_oracle_gain_captured,
       round(quantile(0.1)(100 * (1 - plan_cost / now_cost)), 1) AS cost_saving_pct_p10,
       round(quantile(0.5)(100 * (1 - plan_cost / now_cost)), 1) AS cost_saving_pct_p50,
       round(quantile(0.9)(100 * (1 - plan_cost / now_cost)), 1) AS cost_saving_pct_p90,
       round(quantile(0.1)(100 * (1 - plan_kg / now_kg)), 1) AS co2_saving_pct_p10,
       round(quantile(0.5)(100 * (1 - plan_kg / now_kg)), 1) AS co2_saving_pct_p50,
       round(quantile(0.9)(100 * (1 - plan_kg / now_kg)), 1) AS co2_saving_pct_p90,
       countIf(plan_obj > now_obj) AS origins_worse_than_now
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
