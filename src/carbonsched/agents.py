"""The agent team.

    Orchestrator (Mistral Large 4): plans, delegates, makes the final call
      |- data agent      (LLM)  answers questions by writing read-only ClickHouse SQL
      |- forecast agent  (tool) runs Timestral, stores the forecast, reports ranges and backtest calibration
      |- solver          (tool) deterministic optimiser; the LLMs never do the arithmetic
      |- critic          (LLM)  checks the plan against the runbook; can send it back or escalate
      |- drafter         (LLM)  writes the operator-facing proposal, saved as pending_approval
      |- judge           (LLM)  reviews the draft before it is saved (one redraft), then scores the saved text

Every message, tool call and result is written to `agent_outputs` and traced in Langfuse.
A human approves or rejects the proposal afterwards; no agent can do that.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from . import evaluate, proposals, scheduler
from .config import HORIZON_H, ROOT, settings
from .db import Database, guard_read_only
from .forecast import curves, live_forecast
from .jobs import load as load_jobs
from .tracing import observation, score_trace, trace_id, trace_url

RUNBOOK = (ROOT / "docs" / "RUNBOOK.md").read_text()

SCHEMA_NOTES = """
Tables (ClickHouse, all timestamps UTC):
- grid_hourly(region, metric, ts, value): actuals. metric is 'price_eur_mwh' or 'carbon_g_kwh'.
- forecasts(kind, run_id, made_at, origin_ts, region, metric, ts, step, q10, q50, q90, model, context_len):
  kind is 'live', 'sql' or 'backtest'. Query it with FINAL.
- backtest_scores(scored_at, model, region, metric, horizon, n, mae, mae_naive_24h, mae_naive_168h, wql, coverage_80)
- jobs(job_id, name, team, kind, priority, duration_h, deadline_h, gpus, power_kw, pausable, customer_facing,
  home_region, allowed_regions, dataset_gb): the queue (synthetic).
- decision_eval(eval_id, origin_ts, job_id, action, region, start_ts, plan_cost, plan_kg, now_cost, now_kg,
  oracle_cost, oracle_kg, static_cost, static_kg, carbon_price_eur_t): the decision log. Per replayed day and job, the realized cost (EUR)
  and emissions (kg) of our schedule ('plan'), of starting now at home ('now'), of a no-forecast schedule ('static')
  and of a perfect-foresight schedule ('oracle'). Use only the latest eval_id (argMax(eval_id, evaluated_at)).
  A shift counts as "worse than starting now" when
  plan_cost + carbon_price_eur_t / 1000 * plan_kg > now_cost + carbon_price_eur_t / 1000 * now_kg. Use this definition for rule 8.
- regions(region, country, bidding_zone, gpus): GPU capacity per region per hour (synthetic).
- schedule_proposals, schedule_items, approvals: past proposals and human decisions.
"""

ORCHESTRATOR_PROMPT = f"""You are the orchestrator of a scheduling desk for an ML platform team. You decide when and \
where GPU jobs run so they cost less and emit less, using forecasts of electricity price and carbon intensity.

You do not compute numbers yourself and you never invent them. You delegate:
1. `forecast` to get a fresh Timestral forecast (always first; nothing else works without it).
2. `ask_data_agent` for facts from ClickHouse: the queue, the decision log, past forecasts.
3. `solve_schedule` to get a schedule from the deterministic solver. You choose its parameters.
4. `ask_critic` to check the schedule against the runbook. If the verdict is "revise", change the solver \
parameters or exclusions as the critic says and solve again (at most twice).
5. `draft_proposal` once the critic says "approve" or "escalate". This saves the proposal for a human to approve.

Before drafting, use the data agent at least once to check the decision log for the jobs you plan to shift (runbook rule 8).
You cannot approve a proposal or dispatch a job; only a human can. When something is risky or unclear, say so and ask.
Finish with a short summary for the operator: the proposal id, what you recommend, the range next to each number, \
and any question the human must answer.

{RUNBOOK}
"""

DATA_AGENT_PROMPT = f"""You answer questions about the scheduling data by writing ClickHouse SQL and calling `run_sql`.
Only SELECT statements. Aggregate in SQL; never ask for more than 50 rows. Answer in a few sentences with the exact \
numbers and the SQL you ran. If the data cannot answer the question, say so.
{SCHEMA_NOTES}"""

CRITIC_PROMPT = f"""You are the critic on a scheduling desk. You receive a schedule produced by a deterministic solver, \
the result of the hard checks (computed in code, trust them), forecast calibration from the latest backtest, and the \
track record of each job in the replay. Judge the schedule against the runbook, especially rules 6 to 9.

Reply with JSON only:
{{"verdict": "approve" | "revise" | "escalate",
  "issues": [{{"job_id": "...", "rule": <number>, "problem": "...", "fix": "..."}}],
  "questions_for_human": ["..."],
  "summary": "two sentences"}}

- "revise": the solver should run again with different parameters (say which: carbon_price_eur_t, min_saving_pct, \
exclude_regions, pin_now).
- "escalate": the plan can go to the human, but they must answer your questions first.
- "approve": no rule is broken and nothing needs a question.
Never approve a plan with a hard-check violation.
Compare numbers carefully before you cite a rule: 0.68 coverage is above the 0.65 threshold, and 7 of 51 days is
under one third. Only raise an issue when the number really crosses the threshold in the runbook.

{RUNBOOK}
"""

DRAFTER_PROMPT = """You write the proposal an ML platform lead will approve or reject. Plain English, under 300 words.
1. Recommendation in one sentence, then the totals copied from `headline`: cost and emissions as "median (q90)" \
next to the start-now figure, and the expected saving.
2. A markdown bullet ("- ") per shifted job, each on its own line: job, region, start (UTC), why, cost AND emissions as "median (q90)" against start-now. \
Example: "Defer J04 to Sun 11:00 UTC in ES: EUR 61.0 (q90: 74.2) and 12.1 kg (q90: 15.0), against EUR 93.4 and 40.2 kg now."
3. One line listing the jobs that start now.
4. Replay evidence, copied from `replay_evidence`: measured cost and CO2 saving over the replayed days, the saving of \
the no-forecast baseline next to it, and on how many days the plan did worse than that baseline. Then name the \
shifted job with the most `times_worse_than_now` in `replay_per_job` and give that count.
5. The critic's verdict in words, each of its open questions, and any runbook flag it raised.
6. Last line: "Awaiting approval. Nothing has been dispatched."
Separate the six parts with blank lines. In part 4, say what each count is compared with ("worse than the \\
no-forecast baseline on N of M days").

Hard rules:
- Copy numbers exactly as given. Do NOT add, subtract, divide, average or re-round anything. If a figure you want \
is not in the input, leave it out.
- Never say savings are certain. Never say a job is running, dispatched or approved.
- `days_worse_than_now` counts whole days for the whole queue; per-job misses are in `replay_per_job`. Do not \
turn one into a claim about the other."""


def text_of(content: Any) -> str:
    """Plain text of a model reply. Mistral Large 4 returns a list of chunks (thinking, text)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


class Run:
    """State and audit log for one orchestrator run."""

    def __init__(self, db: Database, llm, review: bool = True) -> None:
        self.db, self.llm, self.review = db, llm, review
        self.run_id = f"run-{uuid.uuid4().hex[:10]}"
        self.seq = 0
        self.tokens_in = self.tokens_out = 0
        self.cost_usd = 0.0
        self.forecast: dict | None = None
        self.items: list[dict] | None = None
        self.params: dict = {}
        self.critique: dict | None = None
        self.proposal_id: str | None = None
        self.revisions = 0
        self._rows: list[dict] = []

    def log(self, agent: str, kind: str, name: str, content: Any, call: dict | None = None) -> None:
        self.seq += 1
        call = call or {}
        self.tokens_in += call.get("tokens_in", 0)
        self.tokens_out += call.get("tokens_out", 0)
        self.cost_usd += call.get("cost_usd", 0.0)
        self._rows.append({
            "run_id": self.run_id, "seq": self.seq, "ts": datetime.now(UTC), "agent": agent, "kind": kind,
            "name": name, "content": content if isinstance(content, str) else json.dumps(content, default=str),
            "model": call.get("model", ""), "tokens_in": call.get("tokens_in", 0),
            "tokens_out": call.get("tokens_out", 0), "latency_ms": call.get("latency_ms", 0),
            "trace_id": trace_id(),
        })

    def persist(self) -> None:
        self.db.insert_df("agent_outputs", pd.DataFrame(self._rows))
        self._rows = []

    def chat(self, agent: str, model: str, messages: list[dict], tools=None, json_mode=False) -> dict:
        call = self.llm.chat(agent, model, messages, tools=tools, json_mode=json_mode)
        msg = call["message"]
        for tc in msg.get("tool_calls") or []:
            self.log(agent, "tool_call", tc["function"]["name"], tc["function"]["arguments"], call)
            call = {**call, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "latency_ms": 0}  # count a call once
        if text_of(msg.get("content")):
            self.log(agent, "message", "", text_of(msg["content"]), call)
        return msg


def _tool(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required or []}}}


ORCHESTRATOR_TOOLS = [
    _tool("forecast", f"Forecast agent. Runs Timestral for the next {HORIZON_H} hours of price and carbon intensity "
          "in every region, stores it in ClickHouse and returns per-region ranges plus backtest calibration.", {}),
    _tool("ask_data_agent", "Data agent. Ask a factual question about the queue, the decision log (decision_eval), "
          "forecasts or past proposals. It writes and runs the SQL.",
          {"question": {"type": "string"}}, ["question"]),
    _tool("solve_schedule", "Deterministic solver. Places every job in a region and hours under the hard runbook rules.", {
        "carbon_price_eur_t": {"type": "number", "description": "Internal carbon price, EUR per tonne CO2. Default 100."},
        "min_saving_pct": {"type": "number", "description": "Runbook rule 4 threshold. Default 3."},
        "exclude_regions": {"type": "array", "items": {"type": "string"},
                            "description": "Regions to leave out, e.g. ones the critic says are miscalibrated."},
        "pin_now": {"type": "array", "items": {"type": "string"},
                    "description": "Job ids that must start now in their home region."}}),
    _tool("ask_critic", "Critic. Checks the latest solved schedule against the runbook. Returns a verdict.", {}),
    _tool("draft_proposal", "Drafter. Writes the operator-facing proposal for the latest schedule and saves it as "
          "pending_approval. Only allowed after the critic returned approve or escalate for that schedule.",
          {"notes": {"type": "string", "description": "Anything the drafter must mention."}}),
]

SQL_TOOL = [_tool("run_sql", "Run one read-only ClickHouse SELECT and get up to 50 rows back.",
                  {"sql": {"type": "string"}}, ["sql"])]


# --- sub-agents and tools -------------------------------------------------------------------------

def data_agent(run: Run, question: str) -> str:
    with observation("data_agent", as_type="agent", input=question) as obs:
        messages = [{"role": "system", "content": DATA_AGENT_PROMPT}, {"role": "user", "content": question}]
        answer = "The data agent ran out of steps without an answer."
        for _ in range(5):
            msg = run.chat("data_agent", settings.subagent_model, messages, tools=SQL_TOOL)
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                answer = text_of(msg.get("content")) or answer
                break
            for tc in calls:
                result = run_sql(run, _args(tc).get("sql", ""))
                messages.append({"role": "tool", "name": "run_sql", "tool_call_id": tc["id"], "content": result})
        obs.update(output=answer)
        return answer


def run_sql(run: Run, sql: str) -> str:
    with observation("clickhouse.run_sql", as_type="tool", input=sql) as obs:
        try:
            df = run.db.query_df(guard_read_only(sql)).head(50)
            result = df.to_csv(index=False)[:6000] if len(df) else "(no rows)"
        except Exception as exc:  # noqa: BLE001  the agent reads the error and fixes its SQL
            result = f"SQL error: {str(exc)[:500]}"
        obs.update(output=result)
        run.log("data_agent", "tool_result", "run_sql", {"sql": sql, "result": result})
        return result


def forecast_agent(run: Run) -> dict:
    with observation("forecast_agent", as_type="agent") as obs:
        fc = live_forecast(run.db)
        run.forecast = fc
        origin = pd.Timestamp(fc["origin_ts"])
        c = curves(run.db, origin, "live", run_id=fc["run_id"])
        regions = []
        for region, g in c.groupby("region"):
            best = g.loc[g.carbon_q50.idxmin()]
            cheap = g.loc[g.price_q50.idxmin()]
            regions.append({
                "region": region,
                "price_eur_mwh": {"now": round(g.price_q50.iloc[0], 1), "median_72h": round(g.price_q50.median(), 1),
                                  "min_q50": round(cheap.price_q50, 1), "min_q90": round(cheap.price_q90, 1),
                                  "min_at": f"{cheap.ts:%a %H:%M}"},
                "carbon_g_kwh": {"now": round(g.carbon_q50.iloc[0], 1), "median_72h": round(g.carbon_q50.median(), 1),
                                 "min_q50": round(best.carbon_q50, 1), "min_q90": round(best.carbon_q90, 1),
                                 "min_at": f"{best.ts:%a %H:%M}"},
                "hours_with_published_price": int(g.price_known.sum()),
            })
        out = {**fc, "horizon_h": HORIZON_H, "regions": regions, "calibration": _calibration(run.db),
               "note": "Published day-ahead prices replace the forecast where they exist (q10=q50=q90)."}
        obs.update(output=out)
        return out


def _calibration(db: Database) -> list[dict]:
    """80% interval coverage per region and metric from the latest backtest (runbook rule 7)."""
    df = db.query_df(
        f"""
        SELECT region, metric, round(sum(coverage_80 * n) / sum(n), 2) AS coverage_80,
               round(100 * (1 - sum(mae * n) / sum(mae_naive_24h * n)), 0) AS pct_better_than_naive_24h
        FROM backtest_scores
        WHERE model = '{settings.timestral_model}'
          AND scored_at = (SELECT max(scored_at) FROM backtest_scores WHERE model = '{settings.timestral_model}')
        GROUP BY region, metric ORDER BY region, metric
        """
    )
    return df.to_dict("records")


def _compact(items: list[dict]) -> list[dict]:
    out = []
    for i in items:
        row = {k: i.get(k) for k in ("job_id", "name", "priority", "customer_facing", "home_region", "action",
                                     "region", "risk_quantile", "reason")}
        if i["action"] != "unschedulable":
            row.update({
                "start": f"{i['start_ts']:%a %d %b %H:%M}", "end": f"{i['end_ts']:%a %d %b %H:%M}",
                "deadline": f"{i['deadline_ts']:%a %d %b %H:%M}",
                "eur_q50": round(i["cost_q50"], 1), "eur_q90": round(i["cost_q90"], 1),
                "kg_q50": round(i["kg_q50"], 1), "kg_q90": round(i["kg_q90"], 1),
                "run_now_eur": round(i["base_cost_q50"], 1), "run_now_kg": round(i["base_kg_q50"], 1),
                "saving_pct_q50": i["saving_pct_q50"], "saving_pct_q90": i["saving_pct_q90"],
            })
        out.append(row)
    return out


def solve_tool(run: Run, carbon_price_eur_t: float = 100.0, min_saving_pct: float = 3.0,
               exclude_regions: list[str] | None = None, pin_now: list[str] | None = None) -> dict:
    if not run.forecast:
        return {"error": "Call `forecast` first."}
    with observation("solver", as_type="tool", input={"carbon_price_eur_t": carbon_price_eur_t,
                     "min_saving_pct": min_saving_pct, "exclude_regions": exclude_regions, "pin_now": pin_now}) as obs:
        jobs = load_jobs(run.db)
        c = curves(run.db, pd.Timestamp(run.forecast["origin_ts"]), "live", run_id=run.forecast["run_id"])
        homes = set(jobs.home_region)
        excluded = [r for r in (exclude_regions or []) if r not in homes]
        ignored = [r for r in (exclude_regions or []) if r in homes]
        c = c[~c.region.isin(excluded)]
        if pin_now:
            mask = jobs.job_id.isin(pin_now)
            jobs.loc[mask, "allowed_regions"] = jobs.loc[mask, "home_region"].map(lambda r: [r])
            jobs.loc[mask, "customer_facing"] = 1  # the solver's "never moves or waits" path
        flags = {j.job_id: (bool(j.customer_facing) and j.job_id not in (pin_now or []), j.home_region)
                 for j in load_jobs(run.db).itertuples(index=False)}
        run.items = scheduler.solve(c, jobs, carbon_price_eur_t, min_saving_pct)
        for it in run.items:
            it["customer_facing"], it["home_region"] = flags[it["job_id"]]
        if pin_now:
            for it in run.items:
                if it["job_id"] in pin_now:
                    it["reason"] = "Pinned to start now at home by the orchestrator."
        run.params = {"carbon_price_eur_t": carbon_price_eur_t, "min_saving_pct": min_saving_pct,
                      "exclude_regions": excluded, "pin_now": pin_now or []}
        run.critique = None
        out = {"params": run.params, "totals": scheduler.totals(run.items), "items": _compact(run.items)}
        if ignored:
            out["ignored_exclusions"] = {r: "Not excluded: it is the home region of a queued job. To keep a job "
                                            "out of it, ask the human; the solver will not strand a job." for r in ignored}
        obs.update(output=out)
        return out


def _track_record(db: Database) -> list[dict]:
    if not evaluate.latest_eval_id(db):
        return []
    return evaluate.by_job(db).to_dict("records")


def critic(run: Run) -> dict:
    if not run.items:
        return {"error": "Call `solve_schedule` first."}
    with observation("critic", as_type="agent") as obs:
        jobs = load_jobs(run.db)
        pinned = set(run.params.get("pin_now", []))
        hard = [p for p in scheduler.check(run.items, jobs)]
        evidence = {
            "schedule": _compact(run.items), "totals": scheduler.totals(run.items), "solver_params": run.params,
            "pinned_by_orchestrator": sorted(pinned),
            "hard_check_violations": hard,
            "forecast_calibration": _calibration(run.db),
            "replay_track_record_per_job": _track_record(run.db),
            "revisions_so_far": run.revisions,
        }
        msg = run.chat("critic", settings.critic_model, [
            {"role": "system", "content": CRITIC_PROMPT},
            {"role": "user", "content": json.dumps(evidence, default=str)}], json_mode=True)
        try:
            verdict = json.loads(text_of(msg.get("content")) or "{}")
        except json.JSONDecodeError:
            verdict = {"verdict": "escalate", "issues": [], "summary": "Critic reply was not valid JSON.",
                       "questions_for_human": ["The critic could not be parsed; please review the plan by hand."]}
        if verdict.get("verdict") not in ("approve", "revise", "escalate"):
            verdict["verdict"] = "escalate"
        # Code has the last word on hard rules: an LLM cannot wave a violation through.
        if hard and verdict["verdict"] == "approve":
            verdict["verdict"] = "escalate"
            verdict.setdefault("questions_for_human", []).append("Hard checks failed: " + "; ".join(hard))
        if verdict["verdict"] == "revise":
            run.revisions += 1
            if run.revisions > 2:
                verdict["verdict"] = "escalate"
                verdict.setdefault("questions_for_human", []).append(
                    "Two revisions did not satisfy the critic; a human should decide.")
        verdict["hard_check_violations"] = hard
        run.critique = verdict
        obs.update(output=verdict)
        return verdict


def drafter(run: Run, notes: str = "") -> dict:
    if not run.items or not run.forecast:
        return {"error": "Nothing to draft: call `forecast` and `solve_schedule` first."}
    if not run.critique:
        return {"error": "The critic has not reviewed this schedule. Call `ask_critic` first."}
    if run.critique["verdict"] == "revise":
        return {"error": "The critic asked for a revision. Solve again and ask the critic again."}
    with observation("drafter", as_type="agent") as obs:
        from .judge import number_grounding

        replay = evaluate.summary(run.db)
        t = scheduler.totals(run.items)
        headline = {
            "cost_eur": f"{t['cost_eur_q50']} (q90: {t['cost_eur_q90']})", "start_now_cost_eur": t["run_now_cost_eur_q50"],
            "emissions_kg": f"{t['kg_co2_q50']} (q90: {t['kg_co2_q90']})", "start_now_emissions_kg": t["run_now_kg_co2_q50"],
            "expected_cost_saving_pct_at_median": t.get("cost_saving_pct_q50"),
            "expected_co2_saving_pct_at_median": t.get("co2_saving_pct_q50"),
            "jobs_by_action": t["by_action"],
        }
        brief = {"headline": headline, "schedule": _compact(run.items), "solver_params": run.params,
                 "critic": run.critique, "replay_evidence": replay, "replay_per_job": _track_record(run.db),
                 "forecast": {k: run.forecast[k] for k in ("origin_ts", "model", "run_id")},
                 "orchestrator_notes": notes}
        messages = [{"role": "system", "content": DRAFTER_PROMPT},
                    {"role": "user", "content": json.dumps(brief, default=str)}]
        msg = run.chat("drafter", settings.drafter_model, messages)
        text = text_of(msg.get("content"))
        # Coded gate: a number that is not in the brief was computed or invented. One redraft, then it ships flagged.
        grounding = number_grounding(text, brief)
        if grounding["ungrounded"]:
            messages += [msg, {"role": "user", "content":
                         f"These numbers are not in the input: {grounding['ungrounded']}. You computed or invented "
                         "them. Rewrite the whole proposal using only numbers copied from the input."}]
            msg = run.chat("drafter", settings.drafter_model, messages)
            text = text_of(msg.get("content")) or text
            grounding = number_grounding(text, brief)
        run.log("drafter", "tool_result", "number_grounding", grounding)
        # Reviewer gate: the judge reads the draft against the same brief. A number in the wrong place
        # passes the coded check but not this one. One redraft; the stored proposal is judged again afterwards.
        from .judge import judge_text

        if not run.review:  # skipped for speed (live demo); the saved text is still judged afterwards
            review = {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "scores": {}, "wrong_numbers": []}
        else:
            review = judge_text(run.llm, text, brief)
        run.tokens_in, run.tokens_out = run.tokens_in + review["tokens_in"], run.tokens_out + review["tokens_out"]
        run.cost_usd += review["cost_usd"]
        faithful = review["scores"].get("faithfulness", {}).get("score", 5.0)
        run.log("judge", "message", "pre_save_review", {"faithfulness": faithful, "wrong": review["wrong_numbers"]})
        if faithful < 4 and review["wrong_numbers"]:
            messages += [msg, {"role": "user", "content":
                         "A reviewer found these errors: " + json.dumps(review["wrong_numbers"], default=str)
                         + ". Fix exactly these and change nothing else. Return the whole proposal."}]
            msg = run.chat("drafter", settings.drafter_model, messages)
            fixed = text_of(msg.get("content"))
            if fixed and not number_grounding(fixed, brief)["ungrounded"]:
                text, grounding = fixed, number_grounding(fixed, brief)
        run.proposal_id = proposals.save(
            run.db, run.items, pd.Timestamp(run.forecast["origin_ts"]), run.forecast["run_id"],
            run.params.get("carbon_price_eur_t", 100.0), "agents", prescription=text,
            critic_verdict=run.critique["verdict"], trace_id=trace_id())
        out = {"proposal_id": run.proposal_id, "status": "pending_approval", "prescription": text,
               "number_grounding": grounding,
               "next_step": f"A human must run: carbonsched approve {run.proposal_id}"}
        obs.update(output=out)
        return out


def _args(tool_call: dict) -> dict:
    raw = tool_call["function"].get("arguments") or "{}"
    try:
        return raw if isinstance(raw, dict) else json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _dispatch(run: Run, name: str, args: dict) -> Any:
    if name == "forecast":
        return forecast_agent(run)
    if name == "ask_data_agent":
        return data_agent(run, str(args.get("question", "")))
    if name == "solve_schedule":
        allowed = {k: args[k] for k in ("carbon_price_eur_t", "min_saving_pct", "exclude_regions", "pin_now") if k in args}
        return solve_tool(run, **allowed)
    if name == "ask_critic":
        return critic(run)
    if name == "draft_proposal":
        return drafter(run, str(args.get("notes", "")))
    return {"error": f"Unknown tool {name}"}


def run_orchestrator(db: Database, llm, question: str, max_steps: int = 14, review: bool = True) -> dict:
    """One full run: plan, forecast, solve, critique, draft. Returns ids, the final text and the cost."""
    run = Run(db, llm, review=review)
    started = time.time()
    with observation("schedule-run", as_type="agent", input=question,
                     metadata={"run_id": run.run_id, "orchestrator": settings.orchestrator_model}) as root:
        messages = [{"role": "system", "content": ORCHESTRATOR_PROMPT}, {"role": "user", "content": question}]
        final = ""
        for _ in range(max_steps):
            msg = run.chat("orchestrator", settings.orchestrator_model, messages, tools=ORCHESTRATOR_TOOLS)
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                final = text_of(msg.get("content"))
                break
            for tc in calls:
                name = tc["function"]["name"]
                try:
                    result = _dispatch(run, name, _args(tc))
                except Exception as exc:  # noqa: BLE001  the orchestrator sees the failure and can react
                    result = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
                content = result if isinstance(result, str) else json.dumps(result, default=str)
                run.log(name, "tool_result", name, content)
                messages.append({"role": "tool", "name": name, "tool_call_id": tc["id"], "content": content[:20000]})
        else:
            final = "Stopped: the orchestrator used all its steps without finishing. A human should take over."
        run.log("orchestrator", "final", "", final)
        tid = trace_id()
        result = {"run_id": run.run_id, "proposal_id": run.proposal_id, "final": final,
                  "critic_verdict": (run.critique or {}).get("verdict"), "tokens_in": run.tokens_in,
                  "tokens_out": run.tokens_out, "cost_usd": round(run.cost_usd, 4), "seconds": round(time.time() - started, 1),
                  "trace_id": tid, "trace_url": trace_url(tid)}
        root.update(output=result)
        # Scored evals on the run itself.
        hard = (run.critique or {}).get("hard_check_violations")
        if hard is not None:
            score_trace("hard_rule_violations", float(len(hard)), "Runbook rules 1-5, checked in code")
        if run.critique:
            score_trace("critic_verdict", run.critique["verdict"])
        score_trace("proposal_drafted", 1.0 if run.proposal_id else 0.0)
        score_trace("run_cost_usd", round(run.cost_usd, 4), "List prices; see .env.example")
        if run.items:
            t = scheduler.totals(run.items)
            if "cost_saving_pct_q50" in t:
                score_trace("expected_cost_saving_pct_q50", t["cost_saving_pct_q50"])
    run.persist()
    return result


COST_SQL = """
SELECT run_id, min(ts) AS started, countIf(kind = 'tool_call') AS tool_calls,
       sum(tokens_in) AS tokens_in, sum(tokens_out) AS tokens_out, sum(latency_ms) / 1000 AS llm_seconds
FROM agent_outputs GROUP BY run_id ORDER BY started DESC LIMIT 10
"""
