"""A synthetic job queue. Nothing here is real workload data; it is shaped like an ML platform team's week."""

from __future__ import annotations

import pandas as pd

from .db import Database

# power_kw is the whole job's draw: roughly 0.45 kW per GPU with host and cooling overhead.
_J = [
    # id, name, team, kind, prio, dur, deadline, gpus, pausable, customer, home, allowed, dataset_gb
    ("J01", "chat-api-serving", "product", "online_inference", 1, 72, 72, 16, 0, 1, "FR", ["FR"], 0),
    ("J02", "llm-finetune-legal-v3", "research", "training", 1, 20, 30, 32, 0, 0, "FR", ["FR", "DE", "NL", "BE"], 400),
    ("J03", "nightly-eval-suite", "research", "batch_inference", 2, 4, 24, 8, 0, 0, "DE", ["DE", "FR", "NL", "SE", "FI", "NO"], 20),
    ("J04", "embedding-backfill-2026Q4", "search", "batch_inference", 3, 18, 72, 16, 1, 0, "DE", ["DE", "FR", "ES", "SE", "NO", "FI", "PT"], 150),
    ("J05", "pretrain-ablation-lr-sweep", "research", "training", 3, 30, 72, 24, 1, 0, "DE", ["DE", "FR", "SE", "NO", "FI"], 800),
    ("J06", "synthetic-data-generation", "data", "batch_inference", 3, 10, 60, 12, 1, 0, "NL", ["NL", "DE", "FR", "ES", "PT", "SE"], 5),
    ("J07", "distill-small-model", "research", "training", 2, 24, 48, 16, 0, 0, "FR", ["FR", "ES", "SE", "NO"], 250),
    ("J08", "customer-batch-transcription", "product", "batch_inference", 1, 6, 10, 8, 0, 0, "FR", ["FR", "DE"], 60),
    ("J09", "rag-index-rebuild", "search", "batch_inference", 2, 8, 36, 8, 1, 0, "ES", ["ES", "FR", "PT"], 90),
    ("J10", "vision-encoder-finetune", "research", "training", 3, 12, 72, 8, 0, 0, "PL", ["PL", "DE", "CZ", "SE", "FI"], 300),
    ("J11", "safety-classifier-retrain", "trust", "training", 2, 6, 24, 4, 0, 0, "IT", ["IT", "FR", "AT", "CH"], 40),
    ("J12", "weekly-benchmark-run", "research", "batch_inference", 3, 5, 72, 8, 1, 0, "FR", ["FR", "DE", "ES", "NL", "SE", "NO", "FI", "PT"], 10),
]

COLUMNS = ["job_id", "name", "team", "kind", "priority", "duration_h", "deadline_h", "gpus", "pausable",
           "customer_facing", "home_region", "allowed_regions", "dataset_gb"]


def sample_jobs() -> pd.DataFrame:
    df = pd.DataFrame(_J, columns=COLUMNS)
    df["power_kw"] = df["gpus"] * 0.45
    return df


def seed(db: Database) -> int:
    db.command("TRUNCATE TABLE jobs")
    df = sample_jobs()
    db.insert_df("jobs", df)
    return len(df)


def load(db: Database) -> pd.DataFrame:
    df = db.query_df("SELECT * FROM jobs FINAL ORDER BY job_id")
    df["allowed_regions"] = df["allowed_regions"].map(list)
    return df


# The live-demo trigger: an urgent job that lands while the queue is already planned.
# It is priority 1 (so it is costed at q90), has no track record in the replay, and its cheapest
# placement is usually abroad, which the runbook says a human must sign off (rule 9).
DEMO_JOB = ("J13", "urgent-safety-finetune", "trust", "training", 1, 10, 20, 16, 0, 0, "DE",
            ["DE", "FR", "SE", "FI"], 200)
DEMO_QUESTION = (
    "A new priority-1 job just landed: J13 urgent-safety-finetune (16 GPUs, 10 hours, due in 20 hours, "
    "home region DE). Re-plan the queue for the next 72 hours. Tell me where and when J13 should run, what it "
    "costs at the median and at q90, and whether it displaces any other job. Keep it quick: ask the data agent "
    "at most two questions."
)


def add_demo_job(db: Database) -> None:
    df = pd.DataFrame([DEMO_JOB], columns=COLUMNS)
    df["power_kw"] = df["gpus"] * 0.45
    db.insert_df("jobs", df)
