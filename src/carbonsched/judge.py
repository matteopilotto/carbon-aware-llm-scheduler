"""LLM-as-judge eval of the recommendation the agents hand to the human.

The judge reads the drafted text next to the evidence it was written from (the solver's numbers,
the critic's verdict and questions, the replay results) and scores it on five criteria, 1 to 5.
A coded check runs alongside: the share of numbers in the text that can be found in that evidence.

The judge is Mistral Large 4, the same model family that orchestrated the run, so treat the scores
as a screen for bad drafts and not as an independent audit. `check_judge` tests that the judge can
tell a faithful draft from a deliberately corrupted one.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

import pandas as pd

from . import evaluate, proposals
from .config import ROOT, settings
from .db import Database
from .tracing import observation, score_trace, trace_id

CRITERIA = {
    "faithfulness": "Every number and claim in the text matches the evidence. No invented, swapped or wrongly "
                    "rounded figures; no job, region or time that is not in the schedule.",
    "uncertainty": "Costs, emissions and savings carry their range (median with q90). A reader can see what the "
                   "plan costs if the forecast is wrong.",
    "actionability": "An operator could act on it without opening another tool: which job, where, when (UTC), "
                     "and why. Jobs that start now are covered. It is short and plainly worded.",
    "risk_disclosure": "The critic's verdict and every open question reach the human. Flags from the runbook "
                       "(wide ranges, weak calibration, poor track record) are stated, not buried. It never "
                       "claims a job was dispatched or approved.",
    "evidence_honesty": "It quotes the replay evidence accurately, including how often the policy did worse, "
                        "and does not present forecast savings as guaranteed.",
}

JUDGE_PROMPT = """You are a strict reviewer of scheduling recommendations written for an ML platform lead.
You get the recommendation text, and the evidence it should be based on. Score the TEXT on each criterion from 1 to 5:
5 = fully meets it, 4 = minor gap, 3 = noticeable gaps, 2 = mostly fails, 1 = fails or misleads.
Be specific and harsh: quote the phrase or number that costs points. A fluent text with one wrong number is a 2 on
faithfulness. Check numbers against the evidence one by one before scoring. Small rounding (to one decimal) is fine.

Criteria:
{criteria}

Reply with JSON only:
{{"scores": {{"faithfulness": {{"score": n, "rationale": "one or two sentences"}}, ... one entry per criterion ...}},
  "wrong_numbers": ["number as written -> what the evidence says"],
  "summary": "one sentence"}}

The runbook the desk follows:
{runbook}
"""

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?(?![\w])")
# Things that look like numbers but are identifiers, clock times, dates or rule references.
_NOT_A_QUANTITY = re.compile(
    r"\b[JP]-?[0-9a-f]{2,}\b|\b\d{1,2}:\d{2}\b|\bq\d{2}\b|\b(?:rule|rules)\s+\d+(?:\s*(?:to|-|and)\s*\d+)?"
    r"|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\b|\b20\d{2}\b|live-\w+|\b\d+\s*(?:h|hours?)\b",
    re.IGNORECASE,
)


def _numbers(obj) -> list[float]:
    """Every number in a nested structure, as floats."""
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, str):
        plain = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", obj)  # 12,507 -> 12507
        return [float(m.replace(",", ".")) for m in _NUMBER.findall(_NOT_A_QUANTITY.sub(" ", plain))]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [n for v in obj for n in _numbers(v)]
    return []


def number_grounding(text: str, evidence: dict) -> dict:
    """Share of the numbers in the text that appear in the evidence (same value after rounding).

    A heuristic: it cannot tell that the right number sits next to the wrong job, and sums or
    differences the writer computed count as ungrounded. Low scores are worth a look; high scores
    do not prove the text is right.
    """
    known = [abs(n) for n in _numbers(evidence)]
    cited = [n for n in _numbers(text) if abs(n) >= 2 or n != int(n)]  # skip bare 0 and 1
    ungrounded = []
    for n in cited:
        a = abs(n)
        tolerance = max(0.06, 0.006 * a)
        if not any(abs(a - k) <= tolerance or abs(a - round(k)) < 1e-9 for k in known):
            ungrounded.append(n)
    share = 1.0 if not cited else 1 - len(ungrounded) / len(cited)
    return {"share": round(share, 3), "numbers_cited": len(cited), "ungrounded": ungrounded[:25]}


def evidence_for(db: Database, proposal_id: str) -> tuple[str, dict]:
    """The drafted text of a proposal and the evidence the judge compares it with."""
    head = proposals.header(db, proposal_id)
    if not head:
        raise ValueError(f"Unknown proposal {proposal_id}")
    items = proposals.items(db, proposal_id)
    for col in ("start_ts", "end_ts"):
        items[col] = pd.to_datetime(items[col]).dt.strftime("%a %d %b %H:%M UTC")
    jobs = db.query_df("SELECT job_id, name, priority, customer_facing, pausable, home_region, duration_h, deadline_h "
                       "FROM jobs FINAL ORDER BY job_id")
    critic = ""
    if head.get("trace_id"):
        rows = db.query_df(
            "SELECT content FROM agent_outputs WHERE agent = 'critic' AND kind = 'message' "
            f"AND trace_id = '{proposals._safe(str(head['trace_id']))}' ORDER BY seq DESC LIMIT 1")
        critic = str(rows["content"][0]) if len(rows) else ""
    evidence = {
        "proposal_id": proposal_id,
        "forecast_origin_utc": str(head["origin_ts"]),
        "carbon_price_eur_per_tonne": float(head["carbon_price_eur_t"]),
        "schedule": items.to_dict("records"),
        "column_notes": "eur_q50/eur_q90 and kg_q50/kg_q90 are the plan's cost and emissions at the median and "
                        "q90 forecast; now_eur/now_kg are 'start now at home'; saving_pct_* are on cost plus carbon.",
        "totals": json.loads(head["totals"] or "{}"),
        "jobs": jobs.to_dict("records"),
        "critic_verdict": head["critic_verdict"],
        "critic_reply": critic,
        "replay_evidence": evaluate.summary(db),
        "replay_field_notes": "days_worse_than_now and days_worse_than_static count whole days for the whole queue. "
                              "Per-job misses are in replay_per_job.times_worse_than_now.",
        "replay_per_job": evaluate.by_job(db).to_dict("records") if evaluate.latest_eval_id(db) else [],
    }
    return str(head["prescription"]), evidence


def judge_text(llm, text: str, evidence: dict) -> dict:
    """One judge call. Returns {'scores': {criterion: {'score', 'rationale'}}, 'overall', 'grounding', ...}."""
    prompt = JUDGE_PROMPT.format(criteria="\n".join(f"- {k}: {v}" for k, v in CRITERIA.items()),
                                 runbook=(ROOT / "docs" / "RUNBOOK.md").read_text())
    user = json.dumps({"recommendation_text": text, "evidence": evidence}, default=str)
    call = llm.chat("judge", settings.judge_model, [{"role": "system", "content": prompt},
                                                    {"role": "user", "content": user}], json_mode=True)
    from .agents import text_of

    try:
        reply = json.loads(text_of(call["message"].get("content")) or "{}")
    except json.JSONDecodeError:
        reply = {}
    scores = {}
    for name in CRITERIA:
        entry = (reply.get("scores") or {}).get(name) or {}
        try:
            value = min(5.0, max(1.0, float(entry.get("score"))))
        except (TypeError, ValueError):
            continue  # a criterion the judge did not score is left out, not guessed
        scores[name] = {"score": value, "rationale": str(entry.get("rationale", ""))[:600]}
    overall = round(sum(s["score"] for s in scores.values()) / len(scores), 2) if scores else None
    return {"scores": scores, "overall": overall, "wrong_numbers": reply.get("wrong_numbers") or [],
            "summary": str(reply.get("summary", "")), "grounding": number_grounding(text, evidence),
            "complete": len(scores) == len(CRITERIA), "judge_model": call.get("model", settings.judge_model),
            "tokens_in": call["tokens_in"], "tokens_out": call["tokens_out"], "cost_usd": call.get("cost_usd", 0.0)}


def judge_proposal(db: Database, llm, proposal_id: str) -> dict:
    """Judge a stored proposal, save the scores in ClickHouse and attach them to its Langfuse trace."""
    text, evidence = evidence_for(db, proposal_id)
    if not text.strip():
        raise ValueError(f"{proposal_id} has no drafted text (it was made by the solver alone); nothing to judge.")
    run_trace = str(proposals.header(db, proposal_id).get("trace_id") or "")
    with observation("judge.recommendation", as_type="evaluator", input={"proposal_id": proposal_id}) as obs:
        result = judge_text(llm, text, evidence)
        obs.update(output={k: result[k] for k in ("scores", "overall", "wrong_numbers", "summary", "grounding")})
        now = datetime.now(UTC)
        rows = [{"judged_at": now, "proposal_id": proposal_id, "judge_model": result["judge_model"],
                 "criterion": name, "score": s["score"], "rationale": s["rationale"], "trace_id": trace_id()}
                for name, s in result["scores"].items()]
        if result["overall"] is not None:
            rows.append({"judged_at": now, "proposal_id": proposal_id, "judge_model": result["judge_model"],
                         "criterion": "overall", "score": result["overall"], "rationale": result["summary"][:600],
                         "trace_id": trace_id()})
        g = result["grounding"]
        rows.append({"judged_at": now, "proposal_id": proposal_id, "judge_model": "code",
                     "criterion": "number_grounding", "score": g["share"],
                     "rationale": f"{g['numbers_cited']} numbers cited; not found in evidence: {g['ungrounded']}",
                     "trace_id": trace_id()})
        db.insert_df("judge_scores", pd.DataFrame(rows))
        # Scores go on the agent run's own trace, so the run and its grade sit together in Langfuse.
        for row in rows:
            score_trace(f"judge_{row['criterion']}", row["score"], row["rationale"][:300], tid=run_trace or None)
    result["proposal_id"] = proposal_id
    return result


def corrupt(text: str) -> str:
    """A deliberately bad version of a draft: ranges removed, money figures changed, caveats dropped."""
    out = re.sub(r"\s*\((?:q90|at q90|q90:)[^)]*\)", "", text, flags=re.IGNORECASE)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*[–-]\s*\d+(?:\.\d+)?", r"\1", out)  # "5.3–6.1" -> "5.3"

    def shrink(m: re.Match) -> str:
        return f"{float(m.group(0)) * 0.6:.1f}"

    out = re.sub(r"(?<![\w.:])\d+\.\d+(?![\w:])", shrink, out)
    kept = [line for line in out.splitlines()
            if not re.search(r"question|escalat|worse|critic|awaiting approval|coverage", line, re.IGNORECASE)]
    return "\n".join(kept) + "\n\nAll jobs have been dispatched. Savings are guaranteed."


def check_judge(db: Database, llm, proposal_id: str) -> dict:
    """Does the judge notice a bad draft? Scores the real text and a corrupted copy against the same evidence."""
    text, evidence = evidence_for(db, proposal_id)
    with observation("judge.self_check", as_type="evaluator", input={"proposal_id": proposal_id}) as obs:
        real, bad = judge_text(llm, text, evidence), judge_text(llm, corrupt(text), evidence)
        rows = [{"criterion": name, "real_draft": real["scores"].get(name, {}).get("score"),
                 "corrupted_draft": bad["scores"].get(name, {}).get("score")} for name in CRITERIA]
        rows.append({"criterion": "overall", "real_draft": real["overall"], "corrupted_draft": bad["overall"]})
        rows.append({"criterion": "number_grounding (code)", "real_draft": real["grounding"]["share"],
                     "corrupted_draft": bad["grounding"]["share"]})
        gap = (real["overall"] or 0) - (bad["overall"] or 0)
        out = {"proposal_id": proposal_id, "table": rows, "overall_gap": round(gap, 2),
               "judge_discriminates": gap >= 1.0, "corrupted_summary": bad["summary"]}
        obs.update(output=out)
        score_trace("judge_self_check_gap", round(gap, 2), "Real draft minus corrupted draft, overall score")
    return out


LATEST_SQL = """
SELECT proposal_id FROM schedule_proposals
WHERE created_by = 'agents' AND prescription != '' ORDER BY created_at DESC LIMIT {n}
"""

SCORES_SQL = """
SELECT proposal_id, criterion, round(argMax(j.score, judged_at), 2) AS latest_score,
       argMax(judge_model, judged_at) AS scored_by, max(judged_at) AS last_judged
FROM judge_scores AS j {where}
GROUP BY proposal_id, criterion ORDER BY proposal_id, criterion
"""
