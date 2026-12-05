# Live demo: an urgent job lands

A three-minute demo for the round-one slot. It follows the five steps the organisers ask for: a live trigger, the orchestrator's plan, the SQL and the Timestral call, the decision with its range, and the Langfuse trace.

## The scenario

The queue of 12 jobs is already planned. Then a new job arrives:

| | |
| --- | --- |
| Job | `J13 urgent-safety-finetune` |
| Size | 16 GPUs, 10 hours, cannot pause |
| Deadline | 20 hours from now |
| Priority | 1 |
| Home region | Germany. Also allowed in France, Sweden and Finland |

The job and the queue are synthetic. The prices, the carbon intensity and the forecast are real and live.

The question sent to the orchestrator:

> A new priority-1 job just landed: J13 urgent-safety-finetune (16 GPUs, 10 hours, due in 20 hours, home region DE). Re-plan the queue for the next 72 hours. Tell me where and when J13 should run, what it costs at the median and at q90, and whether it displaces any other job.

**Why this scenario.** It makes the agents stop and ask. J13 is priority 1, so the solver costs it at q90. The cheapest placement is abroad, and runbook rule 9 says a priority-1 job moved to another country needs a human. J13 also has no track record in the decision log, so rule 8 cannot vouch for the move. In both rehearsals the critic returned `escalate` with exactly that question.

## What happened in rehearsal

Two live runs on December 5, 2026, around 13:30 UTC. Both ran in the same hour on the same forecast origin, so they agree; your numbers will differ because the forecast is live.

| | Rehearsal 1 (`P-8c2a1eed`) | Rehearsal 2 (`P-eed5f582`) |
| --- | --- | --- |
| Plan for J13 | Finland, Sat 21:00 to Sun 07:00 UTC | the same |
| J13 cost | EUR 4.3 (q90: 4.3), against EUR 21.6 now in Germany | the same |
| J13 emissions | 3.1 kg (q90: 4.3), against 43.1 kg now in Germany | the same |
| Whole queue | EUR 302.28 (q90: 333.41) and 102.5 kg (q90: 129.14), against EUR 466.8 and 467.4 kg | the same |
| Critic | `escalate`: priority-1 job moved DE to FI; no replay history for J13 | `escalate` |
| LLM judge, overall | 5.0 of 5 | 5.0 of 5 |
| Time to proposal | 329 s, with the judge reviewing before saving | 113 s, without that review |
| Cost of the run | USD 0.09 | USD 0.08 |

J13's q90 equals its median in rehearsal 1 because Finland's day-ahead prices for those hours were already published. The forecast range shows on emissions (3.1 against 4.3 kg) and on every job scheduled past tomorrow.

A third rehearsal at 14:23 UTC (`P-0ac60081`, 109 s to proposal, critic `escalate`, judge 4.8) is the one shown in the demo video.

**Read the orchestrator's terminal summary before quoting it.** In rehearsal 2 it claimed a replay track record for J13, which has none. The recommendation in the dashboard is checked against the evidence; the terminal summary is not.

## Timing: start the run first

A run takes about two minutes to produce the proposal and another one to two minutes for the judge. That does not fit inside three minutes of talking, so **start it as you begin and talk over a proposal you prepared earlier**.

| Clock | Do | Say |
| --- | --- | --- |
| 0:00 | Terminal: `uv run carbonsched demo` | "A priority-1 job just landed in the queue. The agents are re-planning now; it takes two minutes, so here is the run from an hour ago while they work." |
| 0:15 | Dashboard, Proposal view, pick `P-0ac60081` | "Forecast, then prescribe. Timestral forecast price and carbon intensity for 14 countries, 72 hours ahead. The solver placed 13 jobs. The recommendation is to run J13 in Finland tonight: 4 euros instead of 22, 3 kilos of CO2 instead of 43, with the q90 next to each." |
| 0:50 | Same view: critic verdict and the open question | "The critic stopped it. J13 is priority 1 and the plan moves it out of Germany. The runbook says a human decides that. It also says J13 has no history in our decision log. So the agents ask; they do not dispatch." |
| 1:20 | Evidence view | "Why believe the forecast: 56 held-out days, 29 series, Timestral beats both naive baselines on every one. And the decision: replayed over 51 days, 24.7% cheaper than starting now. The honest part: a solver with no forecast already gets 18.5%, and the same carbon saving. The forecast buys 6 points of cost." |
| 2:00 | Terminal: the run has printed its proposal. Dashboard: Refresh, pick the new proposal | "This is the run you watched start. Same call: Finland, escalated." |
| 2:20 | Click the Langfuse link | "One trace: every LLM call, every SQL query, the Timestral call, cost nine cents, and the judge's scores attached." |
| 2:45 | Dashboard: type a name, Reject or Approve | "And a human decides. This writes one row. Nothing is dispatched." |

If the live run is not back by 2:00, stay on the prepared proposal and say so. Do not wait in silence.

## Before you go on

1. Check the services: `uv run carbonsched status` should show ClickHouse, Timestral, Mistral and Langfuse as configured.
2. Refresh the data if it is more than a few hours old: `uv run carbonsched ingest`. It takes a minute or two.
3. Start the dashboard: `uv run carbonsched ui`. Leave it on the Proposal view with `P-0ac60081` selected. Use this one: it is the only rehearsal proposal that still has its own forecast rows, so the "Forecast behind this decision" charts show no caveat.
4. Log in to Langfuse in the same browser, so the trace link opens without a login page.
5. Do one rehearsal run and note its time: `uv run carbonsched demo`.
6. Make the terminal font large.

## Showing the SQL and the Timestral call

If a judge asks for step 3 of the demo flow:

- **The Timestral call from SQL:** `uv run carbonsched forecast-sql --region FI --metric price_eur_mwh`. ClickHouse builds the history, calls Timestral through `url()` and inserts the forecast in one statement. This has been run on the embedded engine only, not on ClickHouse Cloud, so try it before relying on it.
- **The agents' SQL:** the Agent runs view in the dashboard lists every query the data agent wrote, with its result.
- **Any table:** `uv run carbonsched sql "SELECT model, count(), min(made_at), max(made_at) FROM forecasts GROUP BY model"`.

## Questions to expect

| Question | Answer |
| --- | --- |
| Is this more than "pick the cheapest hour"? | The solver shares GPU capacity across jobs, keeps non-pausable jobs in one block, charges a transfer fee for moving data, and costs urgent jobs at q90. The agents then check the plan against a runbook and the decision log, and escalate what the rules cannot settle. |
| What does the forecast add? | 6.2 points of cost saving over a solver with no forecast (24.7% against 18.5%). On emissions, nothing: moving to a cleaner grid does not need a forecast. The plan was worse than that baseline on 10 of 51 days. |
| Are the intervals calibrated? | Slightly narrow: 77% of actuals fall inside the 80% band. The worst series is Spanish carbon intensity at 68%. |
| How do you know the recommendation text is right? | A coded check rejects any number that is not in the drafter's input, and an LLM judge scores the text against the evidence. The judge scored a deliberately corrupted draft 1.2 of 5 and the real one 4.2. It is the same model family as the orchestrator and nobody has checked it by hand. |
| What is synthetic? | The job queue, GPU capacity per region, power per GPU, the transfer fee and the carbon price. Prices, carbon intensity and forecasts are real. |
| How does the judges' holdout apply? | We brought our own data, so it does not apply directly. The backtest window is 56 days the model was never fitted on, and `carbonsched backtest` re-runs it on any later window. |

## After the demo

`uv run carbonsched demo --reset` removes J13 and restores the 12-job queue. Proposals and runs stay in ClickHouse.
