"""Store schedule proposals and human decisions. Nothing here dispatches a job."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import pandas as pd

from .db import Database
from .scheduler import totals

ITEM_COLUMNS = ["proposal_id", "job_id", "action", "region", "start_ts", "end_ts", "hours", "risk_quantile",
                "cost_q50", "cost_q90", "kg_q50", "kg_q90", "transfer_eur", "base_cost_q50", "base_kg_q50",
                "saving_pct_q50", "saving_pct_q90", "reason"]


def save(db: Database, items: list[dict], origin: pd.Timestamp, forecast_run_id: str, carbon_price: float,
         created_by: str, prescription: str = "", critic_verdict: str = "", trace_id: str = "") -> str:
    """Write a proposal. It stays pending until a human approves or rejects it."""
    pid = f"P-{uuid.uuid4().hex[:8]}"
    db.insert_df("schedule_proposals", pd.DataFrame([{
        "proposal_id": pid, "created_at": datetime.now(UTC), "origin_ts": origin,
        "forecast_run_id": forecast_run_id, "carbon_price_eur_t": carbon_price, "created_by": created_by,
        "trace_id": trace_id, "prescription": prescription, "critic_verdict": critic_verdict,
        "totals": json.dumps(totals(items)),
    }]))
    df = pd.DataFrame(items)
    df["proposal_id"] = pid
    for col in ("start_ts", "end_ts"):
        df[col] = df.get(col, pd.Series(dtype="datetime64[ns, UTC]")).fillna(origin)
    for col in ITEM_COLUMNS:
        if col not in df:
            df[col] = 0.0
    num = df.select_dtypes("number").columns
    df[num] = df[num].fillna(0.0)
    db.insert_df("schedule_items", df[ITEM_COLUMNS])
    return pid


def decide(db: Database, proposal_id: str, decision: str, by: str, note: str = "") -> None:
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    known = db.query_df(f"SELECT count() AS n FROM schedule_proposals WHERE proposal_id = '{_safe(proposal_id)}'")
    if int(known["n"][0]) == 0:
        raise ValueError(f"Unknown proposal {proposal_id}")
    db.insert_df("approvals", pd.DataFrame([{
        "proposal_id": proposal_id, "decision": decision, "decided_by": by,
        "decided_at": datetime.now(UTC), "note": note,
    }]))


LIST_SQL = """
SELECT p.proposal_id AS proposal_id, p.created_at AS created_at, p.created_by AS created_by,
       p.origin_ts AS origin_ts, p.critic_verdict AS critic_verdict,
       if(a.decision = '', 'pending_approval', a.decision) AS status, a.decided_by AS decided_by
FROM schedule_proposals AS p
LEFT JOIN (
    SELECT proposal_id, argMax(decision, decided_at) AS decision, argMax(decided_by, decided_at) AS decided_by
    FROM approvals GROUP BY proposal_id
) AS a ON a.proposal_id = p.proposal_id
ORDER BY p.created_at DESC
LIMIT 20
"""


def _safe(value: str) -> str:
    return "".join(ch for ch in value if ch.isalnum() or ch in "-_")


def items(db: Database, proposal_id: str) -> pd.DataFrame:
    return db.query_df(
        f"""
        SELECT job_id, action, region, start_ts, end_ts, length(hours) AS hours, risk_quantile,
               round(cost_q50, 1) AS eur_q50, round(cost_q90, 1) AS eur_q90,
               round(kg_q50, 1) AS kg_q50, round(kg_q90, 1) AS kg_q90,
               round(base_cost_q50, 1) AS now_eur, round(base_kg_q50, 1) AS now_kg,
               saving_pct_q50, saving_pct_q90, reason
        FROM schedule_items WHERE proposal_id = '{_safe(proposal_id)}' ORDER BY job_id
        """
    )


def header(db: Database, proposal_id: str) -> dict:
    df = db.query_df(f"SELECT * FROM schedule_proposals WHERE proposal_id = '{_safe(proposal_id)}'")
    return df.iloc[0].to_dict() if len(df) else {}
