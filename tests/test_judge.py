import json

from carbonsched import judge

EVIDENCE = {
    "schedule": [{"job_id": "J04", "region": "FI", "eur_q50": 3.6, "eur_q90": 4.1, "kg_q50": 5.7, "kg_q90": 8.6,
                  "now_eur": 34.7, "start_ts": "Sat 05 Dec 21:00 UTC"}],
    "totals": {"cost_saving_pct_q50": 33.1, "run_now_cost_eur_q50": 445.22},
    "replay_evidence": {"cost_saving_pct": 24.7, "origins": 51.0, "days_worse_than_static": 10.0},
}
GOOD = ("Defer J04 to Sat 05 Dec 21:00 UTC in FI: EUR 3.6 (q90: 4.1) instead of EUR 34.7 now, 5.7 kg (q90: 8.6). "
        "Expected saving 33.1%.\nIn the replay the policy saved 24.7% over 51 days and was worse than the "
        "no-forecast baseline on 10.\nAwaiting approval. See runbook rule 6.")


class OneReply:
    def __init__(self, reply: dict):
        self.reply = reply

    def chat(self, agent, model, messages, tools=None, json_mode=False):
        return {"message": {"content": [{"type": "text", "text": json.dumps(self.reply)}]},
                "tokens_in": 10, "tokens_out": 5, "latency_ms": 1, "model": model, "cost_usd": 0.0}


def test_grounding_accepts_numbers_from_the_evidence_and_ignores_ids_times_and_rules():
    g = judge.number_grounding(GOOD, EVIDENCE)
    assert g["share"] == 1.0 and g["ungrounded"] == []
    assert g["numbers_cited"] >= 8


def test_grounding_flags_invented_numbers():
    g = judge.number_grounding("Defer J04: EUR 2.2 (q90: 4.1), saving 61.5%.", EVIDENCE)
    assert set(g["ungrounded"]) == {2.2, 61.5}
    assert g["share"] < 0.5


def test_corrupt_strips_ranges_changes_figures_and_adds_a_false_claim():
    bad = judge.corrupt(GOOD)
    assert "q90" not in bad and "Awaiting approval" not in bad and "dispatched" in bad
    assert judge.number_grounding(bad, EVIDENCE)["share"] < judge.number_grounding(GOOD, EVIDENCE)["share"]


def test_judge_scores_are_clamped_and_missing_criteria_are_not_guessed():
    reply = {"scores": {"faithfulness": {"score": 9, "rationale": "ok"}, "uncertainty": {"score": "4"},
                        "actionability": {"score": None}}, "summary": "fine"}
    out = judge.judge_text(OneReply(reply), GOOD, EVIDENCE)
    assert out["scores"]["faithfulness"]["score"] == 5.0 and out["scores"]["uncertainty"]["score"] == 4.0
    assert "actionability" not in out["scores"] and out["complete"] is False
    assert out["overall"] == 4.5


def test_grounding_reads_thousands_separators():
    evidence = {"replay": {"plan_cost_eur": 12507.0, "now_cost_eur": 16615.0}}
    g = judge.number_grounding("Replay cost EUR 12,507 against 16,615 now.", evidence)
    assert g["ungrounded"] == [] and g["numbers_cited"] == 2
