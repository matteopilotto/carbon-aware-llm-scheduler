import numpy as np
import pandas as pd

from carbonsched import scheduler
from carbonsched.jobs import sample_jobs

ORIGIN = pd.Timestamp("2026-11-02 00:00", tz="UTC")


def make_curves(regions=("FR", "DE", "ES", "NL", "BE", "SE", "NO", "FI", "PT", "PL", "CZ", "IT", "AT", "CH"), hours=72):
    """Daily cycle: cheap and clean at midday, with DE dirtier and pricier than the rest."""
    frames = []
    t = np.arange(hours)
    for k, region in enumerate(regions):
        price = 100 + 60 * np.cos(2 * np.pi * (t - 0) / 24) + (40 if region == "DE" else k)
        carbon = 200 + 120 * np.cos(2 * np.pi * t / 24) + (200 if region == "DE" else 5 * k)
        f = pd.DataFrame({"region": region, "ts": pd.date_range(ORIGIN, periods=hours, freq="h")})
        for q, mult in (("q10", 0.9), ("q50", 1.0), ("q90", 1.2)):
            f[f"price_{q}"], f[f"carbon_{q}"] = price * mult, carbon * mult
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_schedule_passes_every_hard_check():
    jobs = sample_jobs()
    items = scheduler.solve(make_curves(), jobs)
    assert scheduler.check(items, jobs) == []
    assert {i["job_id"] for i in items} == set(jobs.job_id)


def test_customer_facing_job_never_moves():
    jobs = sample_jobs()
    item = next(i for i in scheduler.solve(make_curves(), jobs) if i["job_id"] == "J01")
    assert item["action"] == "run_now" and item["region"] == "FR" and item["start_ts"] == ORIGIN


def test_flexible_job_is_deferred_to_the_cheap_hours():
    jobs = sample_jobs()
    item = next(i for i in scheduler.solve(make_curves(), jobs) if i["job_id"] == "J12")
    assert item["action"] != "run_now"
    assert item["saving_pct_q50"] > 10
    assert item["cost_q90"] >= item["cost_q50"]


def test_risk_quantile_follows_priority_and_slack():
    jobs = sample_jobs().set_index("job_id")
    assert scheduler.risk_quantile(jobs.loc["J02"]) == "q90"  # priority 1
    assert scheduler.risk_quantile(jobs.loc["J11"]) == "q50"  # priority 2, 18 h slack
    assert scheduler.risk_quantile(jobs.loc["J08"]) == "q90"  # 4 h slack


def test_small_gains_do_not_justify_a_shift():
    flat = make_curves()
    for c in flat.columns[2:]:
        flat[c] = 100.0
    roomy = {r: 1000 for r in flat.region.unique()}  # rule out shifts forced by GPU shortage
    items = scheduler.solve(flat, sample_jobs(), capacity=roomy)
    assert all(i["action"] == "run_now" for i in items)


def test_capacity_is_shared_and_shortage_is_escalated():
    jobs = sample_jobs()
    capacity = {r: 8 for r in make_curves().region.unique()}
    items = scheduler.solve(make_curves(), jobs, capacity=capacity)
    stuck = [i for i in items if i["action"] == "unschedulable"]
    assert stuck, "jobs needing more GPUs than any region has must be escalated"
    placed_only = [p for p in scheduler.check(items, jobs, capacity) if "not placed" not in p]
    assert placed_only == []


def test_check_catches_a_missed_deadline():
    jobs = sample_jobs()
    items = scheduler.solve(make_curves(), jobs)
    late = next(i for i in items if i["job_id"] == "J08")
    late["end_ts"] = late["deadline_ts"] + pd.Timedelta(hours=1)
    assert any("J08" in p and "deadline" in p for p in scheduler.check(items, jobs))


def test_starting_every_job_now_at_home_fits_capacity():
    """The eval's "start now" reference must itself be feasible."""
    jobs = sample_jobs()
    booked = jobs.groupby("home_region").gpus.sum()
    assert all(booked[r] <= scheduler.CAPACITY[r] for r in booked.index)


def test_rule_4_applies_to_pausable_jobs():
    nearly_flat = make_curves()
    for c in nearly_flat.columns[2:]:
        nearly_flat[c] = 100.0
    late = nearly_flat.ts >= ORIGIN + pd.Timedelta(hours=40)
    for c in nearly_flat.columns[2:]:
        nearly_flat.loc[late, c] = 99.0  # a 1% gain, under the 3% threshold
    roomy = {r: 1000 for r in nearly_flat.region.unique()}
    items = scheduler.solve(nearly_flat, sample_jobs(), capacity=roomy)
    assert all(i["action"] == "run_now" for i in items)


def test_ties_go_to_home_and_the_earliest_start():
    flat = make_curves()
    for c in flat.columns[2:]:
        flat[c] = 100.0
    roomy = {r: 1000 for r in flat.region.unique()}
    items = scheduler.solve(flat, sample_jobs(), min_saving_pct=0.0, capacity=roomy)
    assert all(i["start_ts"] == ORIGIN and i["action"] == "run_now" for i in items)
