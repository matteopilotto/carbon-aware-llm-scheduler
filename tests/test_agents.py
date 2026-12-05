"""The agent loop end to end with a scripted LLM and a temporary embedded ClickHouse.

No network: Timestral is replaced by a synthetic forecast already stored in the database.
This tests the plumbing and the guard rails, not the quality of a real model's decisions.
"""

import dataclasses
import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from carbonsched import agents, jobs, proposals
from carbonsched import db as dbmod
from tests.test_scheduler import ORIGIN, make_curves


class ScriptedLLM:
    """Replays a fixed list of replies per agent and records what it was sent."""

    def __init__(self, script: dict[str, list[dict]]):
        self.script = {k: list(v) for k, v in script.items()}
        self.seen: list[tuple[str, list[dict]]] = []

    def chat(self, agent, model, messages, tools=None, json_mode=False):
        self.seen.append((agent, list(messages)))
        return {"message": self.script[agent].pop(0), "tokens_in": 100, "tokens_out": 20,
                "latency_ms": 5, "model": model}


def call(name: str, **args) -> dict:
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": f"c-{name}", "function": {"name": name, "arguments": json.dumps(args)}}]}


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ch")
    original = dbmod.settings
    dbmod.settings = dataclasses.replace(original, ch_host="", local_dir=tmp)
    database = dbmod.Database()
    database.init_schema()
    jobs.seed(database)
    long = make_curves().melt(id_vars=["region", "ts"])
    long[["m", "q"]] = long.variable.str.split("_", expand=True)
    wide = long.pivot_table(index=["region", "ts", "m"], columns="q", values="value").reset_index()
    wide["metric"] = wide.m.map({"price": "price_eur_mwh", "carbon": "carbon_g_kwh"})
    wide["step"] = ((wide.ts - ORIGIN) / pd.Timedelta(hours=1)).astype(int) + 1
    wide = wide.assign(kind="live", run_id="live-test", made_at=datetime.now(UTC), origin_ts=ORIGIN,
                       model="timestral-209m", context_len=1024)
    database.insert_df("forecasts", wide.drop(columns=["m"]))
    yield database
    dbmod.settings = original


@pytest.fixture()
def fake_forecast(monkeypatch):
    monkeypatch.setattr(agents, "live_forecast", lambda db: {
        "run_id": "live-test", "origin_ts": ORIGIN.isoformat(), "series": 28, "rows": 2016,
        "model": "timestral-209m", "skipped_stale": [], "timestral_latency_ms": 1})


def test_full_run_ends_in_a_pending_proposal(database, fake_forecast):
    llm = ScriptedLLM({
        "orchestrator": [
            call("forecast"),
            call("ask_data_agent", question="How many jobs are in the queue?"),
            call("solve_schedule", carbon_price_eur_t=100),
            call("draft_proposal"),          # too early: the critic has not seen the plan
            call("ask_critic"),
            call("draft_proposal", notes="Mention the solar peak."),
            say("Proposal drafted and waiting for approval."),
        ],
        "data_agent": [call("run_sql", sql="SELECT count() AS n FROM jobs"), say("There are 12 jobs.")],
        "critic": [say(json.dumps({"verdict": "approve", "issues": [], "questions_for_human": [], "summary": "ok"}))],
        # The first draft cites figures that are not in the brief, so the coded gate asks for a redraft.
        "drafter": [say("Defer J12 to midday: EUR 987.6 (q90: 1234.5). Awaiting approval."),
                    say("Defer J12 to midday in DE. Awaiting approval. Nothing has been dispatched."),
                    say("Defer J12 to midday in FR. Awaiting approval. Nothing has been dispatched.")],
        # The pre-save reviewer catches what the coded check cannot: a wrong region.
        "judge": [say(json.dumps({"scores": {"faithfulness": {"score": 2, "rationale": "wrong region"}},
                                  "wrong_numbers": ["J12 in DE -> evidence says another region"], "summary": "x"}))],
    })
    result = agents.run_orchestrator(database, llm, "Schedule the queue.")

    assert result["proposal_id"] and result["critic_verdict"] == "approve"
    assert result["tokens_in"] == 100 * len(llm.seen)

    # The invented numbers triggered exactly one redraft, and the clean text is what was stored.
    drafts = [msgs for a, msgs in llm.seen if a == "drafter"]
    assert len(drafts) == 3 and "987.6" in drafts[1][-1]["content"] and "wrong_numbers" not in drafts[2][-1]["content"]
    assert "another region" in drafts[2][-1]["content"]
    stored = proposals.header(database, result["proposal_id"])["prescription"]
    assert "987.6" not in stored and "in FR" in stored

    # The early draft was refused and the orchestrator was told why.
    refusals = [m["content"] for _, msgs in llm.seen for m in msgs
                if m.get("role") == "tool" and m.get("name") == "draft_proposal"]
    assert "ask_critic" in refusals[0]

    # The data agent got real rows back from ClickHouse.
    sql_results = [m["content"] for a, msgs in llm.seen if a == "data_agent" for m in msgs if m.get("role") == "tool"]
    assert "12" in sql_results[-1]

    # Stored: the proposal is pending, every job has an item, and the run is in agent_outputs.
    listing = database.query_df(proposals.LIST_SQL).set_index("proposal_id")
    assert listing.loc[result["proposal_id"], "status"] == "pending_approval"
    assert len(proposals.items(database, result["proposal_id"])) == 12
    logged = database.query_df(f"SELECT agent, kind FROM agent_outputs WHERE run_id = '{result['run_id']}'")
    assert {"orchestrator", "data_agent", "critic", "drafter"} <= set(logged.agent)

    # Only a human decision changes the status.
    proposals.decide(database, result["proposal_id"], "approved", "matteo")
    listing = database.query_df(proposals.LIST_SQL).set_index("proposal_id")
    assert listing.loc[result["proposal_id"], "status"] == "approved"


def test_critic_cannot_approve_a_hard_rule_violation(database, fake_forecast, monkeypatch):
    monkeypatch.setattr(agents.scheduler, "check", lambda items, jobs: ["J08: ends after its deadline"])
    llm = ScriptedLLM({
        "orchestrator": [call("forecast"), call("solve_schedule"), call("ask_critic"), say("Escalated.")],
        "critic": [say(json.dumps({"verdict": "approve", "issues": [], "summary": "looks fine"}))],
    })
    result = agents.run_orchestrator(database, llm, "Schedule the queue.")
    assert result["critic_verdict"] == "escalate"
    assert result["proposal_id"] is None


def test_data_agent_cannot_write(database):
    run = agents.Run(database, ScriptedLLM({}))
    assert "SQL error" in agents.run_sql(run, "INSERT INTO approvals VALUES ('P-1','approved','agent',now(),'')")
    assert int(database.query_df("SELECT count() AS n FROM approvals WHERE decided_by = 'agent'")["n"][0]) == 0


def test_text_of_flattens_chunked_replies():
    chunks = [{"type": "thinking", "thinking": [{"type": "text", "text": "hidden"}]},
              {"type": "text", "text": "Proposal "}, {"type": "text", "text": "drafted."}]
    assert agents.text_of(chunks) == "Proposal drafted."
    assert agents.text_of("plain") == "plain" and agents.text_of(None) == ""


def test_excluding_a_home_region_is_reported_not_silently_dropped(database, fake_forecast):
    run = agents.Run(database, ScriptedLLM({}))
    agents.forecast_agent(run)
    out = agents.solve_tool(run, exclude_regions=["ES", "FI"])
    assert "ES" in out["ignored_exclusions"] and out["params"]["exclude_regions"] == ["FI"]
    assert all(i["region"] != "FI" for i in out["items"])
