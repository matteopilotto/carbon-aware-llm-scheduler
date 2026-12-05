"""Deterministic solver: place each job in a region and a set of hours.

The agents never do this arithmetic themselves. They call the solver, read its numbers,
check them against the runbook and decide what to put in front of a human.

Objective per job-hour, in EUR:  kW * (price / 1000  +  carbon_price / 1e6 * carbon_intensity)
with price in EUR/MWh, carbon intensity in gCO2eq/kWh and an internal carbon price in EUR/tCO2.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .regions import CAPACITY

EGRESS_EUR_PER_GB = 0.02  # synthetic fee for moving a job's dataset out of its home region
TIGHT_SLACK_H = 12


def risk_quantile(job) -> str:
    """Runbook rule 3: priority-1 jobs and jobs with little slack are costed at q90."""
    slack = int(job.deadline_h) - int(job.duration_h)
    return "q90" if int(job.priority) == 1 or slack < TIGHT_SLACK_H else "q50"


def _arrays(curves: pd.DataFrame) -> tuple[dict, pd.DatetimeIndex]:
    out = {}
    hours = pd.DatetimeIndex(sorted(curves.ts.unique()))
    for region, g in curves.groupby("region"):
        g = g.set_index("ts").reindex(hours)
        out[region] = {c: g[c].to_numpy(float) for c in g.columns if c.startswith(("price_q", "carbon_q"))}
    return out, hours


def _cost(arr: dict, q: str, idx: np.ndarray, kw: float) -> tuple[float, float]:
    """(EUR, kgCO2eq) of drawing kw over the hours idx, at quantile q."""
    return float(arr[f"price_{q}"][idx].sum() * kw / 1000), float(arr[f"carbon_{q}"][idx].sum() * kw / 1000)


def _objective(arr: dict, q: str, kw: float, carbon_price: float) -> np.ndarray:
    return kw * (arr[f"price_{q}"] / 1000 + carbon_price / 1e6 * arr[f"carbon_{q}"])


def solve(
    curves: pd.DataFrame,
    jobs: pd.DataFrame,
    carbon_price_eur_t: float = 100.0,
    min_saving_pct: float = 3.0,
    capacity: dict[str, int] | None = None,
) -> list[dict]:
    """Return one schedule item per job. Jobs are placed in priority order against shared GPU capacity."""
    arrays, hours = _arrays(curves)
    H = len(hours)
    origin = hours[0]
    free = {r: np.full(H, (capacity or CAPACITY).get(r, 0), dtype=float) for r in arrays}
    order = jobs.sort_values(["customer_facing", "priority", "deadline_h"], ascending=[False, True, True])
    items = []

    for job in order.itertuples(index=False):
        d, kw, gpus = int(job.duration_h), float(job.power_kw), int(job.gpus)
        window = min(int(job.deadline_h), H)
        q = risk_quantile(job)
        home = job.home_region
        item = {"job_id": job.job_id, "name": job.name, "priority": int(job.priority), "risk_quantile": q,
                "deadline_ts": origin + pd.Timedelta(hours=int(job.deadline_h))}

        if home not in arrays:
            items.append({**item, "action": "unschedulable", "region": home, "hours": [],
                          "reason": f"No forecast for home region {home}; needs a human."})
            continue

        base_idx = np.arange(min(d, H))
        base_obj = float(_objective(arrays[home], "q50", kw, carbon_price_eur_t)[base_idx].sum())
        base_cost, base_kg = _cost(arrays[home], "q50", base_idx, kw)

        # Candidates: (objective at the job's risk quantile incl. transfer, region, hour indices)
        candidates = []
        regions = [home] if job.customer_facing else [r for r in job.allowed_regions if r in arrays]
        for r in regions:
            ok = free[r][:window] >= gpus
            obj = _objective(arrays[r], q, kw, carbon_price_eur_t)[:window]
            transfer = 0.0 if r == home else float(job.dataset_gb) * EGRESS_EUR_PER_GB
            if d > window:
                continue
            if job.customer_facing:
                starts = [0] if ok[:d].all() else []
                candidates += [(float(obj[:d].sum()), r, np.arange(d)) for _ in starts]
            elif job.pausable:
                if r == home and ok[:d].all():
                    # "Start now" must always be on the table so rule 4 can pick it.
                    candidates.append((float(obj[:d].sum()), r, np.arange(d)))
                feasible = np.flatnonzero(ok)
                if len(feasible) >= d:
                    idx = np.sort(feasible[np.argsort(obj[feasible], kind="stable")[:d]])
                    candidates.append((float(obj[idx].sum()) + transfer, r, idx))
            else:
                csum = np.concatenate([[0.0], np.cumsum(obj)])
                bad = np.concatenate([[0], np.cumsum(~ok)])
                for s in range(window - d + 1):
                    if bad[s + d] - bad[s] == 0:
                        candidates.append((float(csum[s + d] - csum[s]) + transfer, r, np.arange(s, s + d)))

        if not candidates:
            why = ("longer than the forecast horizon or its deadline" if d > window
                   else "no allowed region has enough free GPUs before the deadline")
            items.append({**item, "action": "unschedulable", "region": home, "hours": [],
                          "base_cost_q50": base_cost, "base_kg_q50": base_kg,
                          "reason": f"Cannot place: {why}. Needs a human."})
            continue

        # Ties (flat curves, equal hours) go to the home region, then to the earliest start.
        best = min(candidates, key=lambda c: (round(c[0], 6), c[1] != home, int(c[2][0]), int(c[2][-1])))
        now = [c for c in candidates if c[1] == home and len(c[2]) and c[2][0] == 0 and c[2][-1] == d - 1]
        reason = ""
        if job.customer_facing:
            reason = "Runbook rule 1: customer-facing inference never moves or waits."
        elif now:
            gain = now[0][0] - best[0]
            pct = 100 * gain / abs(now[0][0]) if now[0][0] else 0.0
            if pct < min_saving_pct:
                best = now[0]
                reason = (f"Runbook rule 4: best alternative saves {max(pct, 0):.1f}% at {q}, "
                          f"under the {min_saving_pct:.0f}% threshold, so it starts now.")
        _, region, idx = best
        for i in idx:
            free[region][i] -= gpus

        transfer = 0.0 if region == home else float(job.dataset_gb) * EGRESS_EUR_PER_GB
        cost50, kg50 = _cost(arrays[region], "q50", idx, kw)
        cost90, kg90 = _cost(arrays[region], "q90", idx, kw)
        obj50 = float(_objective(arrays[region], "q50", kw, carbon_price_eur_t)[idx].sum()) + transfer
        obj90 = float(_objective(arrays[region], "q90", kw, carbon_price_eur_t)[idx].sum()) + transfer
        starts_now = idx[0] == 0
        action = {(True, True): "run_now", (True, False): "defer", (False, True): "move",
                  (False, False): "move_and_defer"}[(region == home, bool(starts_now))]
        if action == "run_now" and len(idx) and idx[-1] != d - 1:
            action = "defer"  # pausable job at home that starts now but spreads its hours out
        if not reason:
            when = "now" if starts_now else f"at {hours[idx[0]]:%a %d %b %H:%M} UTC"
            split = f" in {_segments(idx)} segments" if _segments(idx) > 1 else ""
            reason = (f"Costed at {q} ({'priority 1 or tight slack' if q == 'q90' else 'flexible'}). "
                      f"Cheapest feasible plan: {region} {when}{split}.")
        items.append({
            **item, "action": action, "region": region,
            "start_ts": hours[idx[0]], "end_ts": hours[idx[-1]] + pd.Timedelta(hours=1),
            "hours": [hours[i] for i in idx],
            "cost_q50": cost50 + transfer, "cost_q90": cost90 + transfer, "kg_q50": kg50, "kg_q90": kg90,
            "transfer_eur": transfer, "base_cost_q50": base_cost, "base_kg_q50": base_kg,
            # A job that starts now at home is the baseline itself, so its saving is zero by definition.
            "saving_pct_q50": 0.0 if action == "run_now" else _pct(base_obj, obj50),
            "saving_pct_q90": 0.0 if action == "run_now" else _pct(base_obj, obj90),
            "reason": reason,
        })
    return sorted(items, key=lambda i: i["job_id"])


def _segments(idx: np.ndarray) -> int:
    return int(1 + (np.diff(idx) > 1).sum()) if len(idx) else 0


def _pct(base: float, plan: float) -> float:
    if not base or math.isnan(base) or base <= 0:
        return 0.0
    return round(100 * (base - plan) / base, 1)


def totals(items: list[dict]) -> dict:
    placed = [i for i in items if i["action"] != "unschedulable"]
    s = lambda k: round(sum(i.get(k, 0.0) for i in placed), 2)
    out = {
        "jobs": len(items), "unschedulable": len(items) - len(placed),
        "by_action": pd.Series([i["action"] for i in items]).value_counts().to_dict(),
        "cost_eur_q50": s("cost_q50"), "cost_eur_q90": s("cost_q90"),
        "kg_co2_q50": s("kg_q50"), "kg_co2_q90": s("kg_q90"),
        "run_now_cost_eur_q50": s("base_cost_q50"), "run_now_kg_co2_q50": s("base_kg_q50"),
    }
    if out["run_now_cost_eur_q50"] > 0:
        out["cost_saving_pct_q50"] = round(100 * (1 - out["cost_eur_q50"] / out["run_now_cost_eur_q50"]), 1)
    if out["run_now_kg_co2_q50"] > 0:
        out["co2_saving_pct_q50"] = round(100 * (1 - out["kg_co2_q50"] / out["run_now_kg_co2_q50"]), 1)
    return out


def check(items: list[dict], jobs: pd.DataFrame, capacity: dict[str, int] | None = None) -> list[str]:
    """Hard runbook checks, computed in code. An empty list means no violations."""
    cap = capacity or CAPACITY
    by_id = {j.job_id: j for j in jobs.itertuples(index=False)}
    problems, load = [], {}
    for it in items:
        job = by_id[it["job_id"]]
        if it["action"] == "unschedulable":
            problems.append(f"{job.job_id}: not placed ({it['reason']})")
            continue
        if it["end_ts"] > it["deadline_ts"]:
            problems.append(f"{job.job_id}: ends {it['end_ts']} after its deadline {it['deadline_ts']}")
        if len(it["hours"]) != int(job.duration_h):
            problems.append(f"{job.job_id}: {len(it['hours'])} hours scheduled, needs {job.duration_h}")
        if it["region"] not in list(job.allowed_regions):
            problems.append(f"{job.job_id}: region {it['region']} is not allowed")
        if job.customer_facing and it["action"] != "run_now":
            problems.append(f"{job.job_id}: customer-facing job was moved or delayed")
        if not job.pausable and _segments(np.array([h.value for h in it["hours"]]) // 3_600_000_000_000) > 1:
            problems.append(f"{job.job_id}: non-pausable job was split")
        for h in it["hours"]:
            load[(it["region"], h)] = load.get((it["region"], h), 0) + int(job.gpus)
    for (region, h), used in load.items():
        if used > cap.get(region, 0):
            problems.append(f"{region} {h}: {used} GPUs booked, capacity {cap.get(region, 0)}")
    return problems
