# Carbon- and price-aware LLM job scheduler

Tells an ML platform team **when and where to run each training or batch-inference job** so it costs less and emits less. It forecasts electricity price and carbon intensity for 15 European countries, schedules a GPU job queue against those forecasts, and puts a proposal in front of a human to approve.

Built on December 5, 2026 for the *Ahead of Time* hackathon (Mistral × ClickHouse, open track). Everything in this repo was written during the event.

| Role | Tool | Where |
| --- | --- | --- |
| Forecasts | **Timestral** (`timestral-209m`), q10 / q50 / q90 for every hour | [forecast.py](src/carbonsched/forecast.py) |
| Orchestrates | **Mistral Large 4** (`mistral-large-4-0`) as orchestrator and critic, a smaller Mistral model for the data agent and drafter | [agents.py](src/carbonsched/agents.py) |
| Data and SQL | **ClickHouse**: raw data, every forecast, every agent output, every decision | [schema.sql](sql/schema.sql) |
| Traces and scores | **Langfuse**: every LLM call, tool call and SQL query, plus eval scores | [tracing.py](src/carbonsched/tracing.py) |

## Status

Everything below has been run end to end on December 5, 2026.

| Part | State |
| --- | --- |
| Ingest, Timestral forecasts, backtest, solver, decision eval | Run on real data, on ClickHouse Cloud and on the embedded engine with identical results |
| Agent team (orchestrator, data agent, critic, drafter) | Run live five times on Mistral Large 4. A run took 100 to 220 seconds and 100k to 160k input tokens, and ended in a `pending_approval` proposal. The three runs with cost tracking came to USD 0.09 to 0.11 at list prices |
| Langfuse | Each run is one trace with nested agent, tool and LLM observations (71 in the first run) and scores for critic verdict, coded rule violations, expected saving and cost. Backtest and decision-eval results are logged as scores too |
| Dashboard | Every view loads against the live database without errors; the approve and reject buttons were tested with the write stubbed out, and the "Solve now" button was not clicked |
| Timestral called from inside ClickHouse with `url()` | Run on the embedded engine only |

Scored evals: the forecast backtest, the decision replay, the coded rule checks, and an LLM judge on the recommendation the human reads (below). No human has graded the recommendations.

## Live demo

`uv run carbonsched demo` injects an urgent priority-1 job into the queue and has the agents re-plan around it. In both rehearsals the critic escalated, because the cheapest plan moves a priority-1 job out of its home country. The timed script, with what to show and say, is in [docs/DEMO.md](docs/DEMO.md).

## Dashboard

`uv run carbonsched ui` opens four views: the proposal a human approves or rejects, the forecast with its q10 to q90 band per region, the evidence (backtest and decision replay) and the agent run transcripts.

![Proposal view: totals with q90, drafted recommendation, approval form, judge scores, timeline](docs/dashboard-proposal.png)

![Evidence view: Timestral against naive baselines, interval coverage, decision replay](docs/dashboard-evidence.png)

## Results

### Forecast backtest

Rolling origin, one forecast per day at 00:00 UTC for 56 days (October 8 to December 2, 2026), 72 hours ahead, 29 series, 116,928 forecast points. Each forecast saw only data before its origin. Baselines are the same hour on the last day before the origin (naive 24h) and the same hour a week earlier (naive 168h). The scoring is one SQL statement ([backtest.py](src/carbonsched/backtest.py)).

| Metric | Horizon | MAE Timestral | MAE naive 24h | MAE naive 168h | Better than naive 24h | 80% interval coverage |
| --- | --- | --- | --- | --- | --- | --- |
| Carbon intensity (gCO2eq/kWh) | 1–24h | 24.07 | 38.38 | 60.20 | 37.3% | 0.784 |
| | 25–48h | 40.35 | 47.00 | 59.92 | 14.1% | 0.770 |
| | 49–72h | 44.26 | 52.03 | 58.79 | 14.9% | 0.772 |
| Day-ahead price (EUR/MWh) | 1–24h | 28.67 | 42.68 | 63.57 | 32.8% | 0.782 |
| | 25–48h | 44.18 | 56.72 | 65.46 | 22.1% | 0.753 |
| | 49–72h | 50.13 | 64.14 | 66.07 | 21.8% | 0.756 |

- Timestral beat both baselines on **all 29 series at every horizon**.
- The intervals are slightly too narrow: about 77% of actuals fall inside the 80% band. The worst series is Spanish carbon intensity at 68%.
- Day-ahead prices for tomorrow are published around noon, so the 1–24h price row is of limited practical use; the price forecast matters from the second day on.

### Decision eval

The 12-job queue was replayed on each backtest day and every schedule was costed with what really happened ([evaluate.py](src/carbonsched/evaluate.py)). 51 days were scored; 5 were skipped because a job's home region had a gap in its actuals.

| Schedule | Cost (EUR) | Saving | Emissions (kg CO2eq) | Saving |
| --- | --- | --- | --- | --- |
| Start now, at home | 16,615 | | 16,486 | |
| No forecast: solver on each region's trailing 7-day mean | 13,538 | 18.5% | 4,917 | 70.2% |
| **Timestral forecast + solver** | **12,507** | **24.7%** | **4,984** | **69.8%** |
| Same solver with perfect foresight | 11,480 | 30.9% | 5,102 | 69.1% |

- **What the forecast adds is cost, not carbon.** Almost all of the emissions saving comes from moving jobs to cleaner grids (Sweden, Finland, Norway, France), which the no-forecast baseline also does. The forecast adds 6.2 points of cost saving by choosing the hours.
- The forecast schedule captured **83.8%** of the gain the same solver reaches with perfect foresight, measured on cost plus carbon at EUR 100 per tonne. That solver is greedy, so this is the ceiling of the policy and not a global optimum.
- Per day, cost saving against "start now" ranged from 12.6% (10th percentile) through 25.7% (median) to 31.6% (90th percentile). It was never worse than "start now" over a whole day, and it was worse than the no-forecast baseline on 10 of 51 days, measured on cost plus carbon.
- Every schedule passed the coded checks over all 51 days: deadlines, allowed regions, GPU capacity, unbroken blocks and customer-facing jobs left alone. Rules 3 and 4 are enforced inside the solver and covered by unit tests, not re-checked per schedule.
- The backtest solver was given no published day-ahead prices, so these figures understate what a live run knows.

Absolute euros are small because the queue is small (4 to 32 GPUs per job). The percentages are the result.

### LLM judge on the recommendation

The judge ([judge.py](src/carbonsched/judge.py)) is Mistral Large 4. It reads the drafted text next to the evidence it was written from and scores five criteria from 1 to 5: faithfulness, uncertainty, actionability, risk disclosure and evidence honesty. A coded check runs beside it: the share of numbers in the text that appear in the evidence. Scores are stored in `judge_scores` and attached to the run's Langfuse trace.

| | Overall | Faithfulness | Uncertainty | Actionability | Risk disclosure | Evidence honesty | Numbers found in evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First judged proposal (`P-b08e585c`) | 2.8 | 2 | 3 | 5 | 2 | 2 | 96% |
| After tightening the drafter (`P-18a5ce46`) | 4.2 | 2 | 4 | 5 | 5 | 5 | 100% |
| With the judge reviewing before saving (`P-3759292c`) | 4.4 | 5 | 4 | 4 | 5 | 4 | 100% |
| `P-18a5ce46`, deliberately corrupted | 1.2 | 1 | 1 | 2 | 1 | 1 | 39% |

- **The first verdict was right.** The drafter had computed a saving that mixed quantiles, claimed no shifted job was ever worse than starting now (one was, on 7 of 51 days) and left out emissions. The drafter now gets its totals precomputed, is forbidden arithmetic, and is sent back once if a number is not in its brief.
- **The second draft still had one wrong number**: a job's q90 emissions written where the median belonged. The coded check cannot see that (the number exists, in the wrong place); the judge did. The judge now also reviews each draft before it is saved and can send it back once. In the one live run since, the review passed the draft (faithfulness 5), so the send-back path has only been exercised by a unit test.
- **The judge can tell good from bad.** `carbonsched judge-check` scores a draft and a corrupted copy (ranges stripped, figures changed, a false "dispatched" claim added) against the same evidence: 4.2 against 1.2.
- **Limits.** Four judgements are a smoke test, not a benchmark, and the three proposals were written by three different versions of the drafter. The judge is the same model family as the orchestrator and no human has checked its scores, so use it to screen drafts, not as an audit.

## How it works

```
Energy-Charts API ──► grid_raw ──SQL──► grid_hourly ──► Timestral ──► forecasts
                                                                          │
     Orchestrator (Mistral Large 4): plans, delegates, makes the final call
        ├─ data agent      LLM   writes read-only SQL over ClickHouse
        ├─ forecast agent  tool  runs Timestral, reports ranges and calibration
        ├─ solver          tool  deterministic; places jobs under the hard rules
        ├─ critic          LLM   checks the plan against the runbook
        ├─ drafter         LLM   writes the proposal; coded number check, one redraft
        └─ judge           LLM   reviews the draft, then scores what is saved ──► pending_approval
                                                              │
                                    human: carbonsched approve / reject
```

- **The LLMs never do arithmetic.** Costs, emissions and savings come from the solver ([scheduler.py](src/carbonsched/scheduler.py)); the agents choose its parameters, question its output and explain it.
- **The range drives the decision.** Priority-1 jobs and jobs with under 12 hours of slack are costed at q90. Flexible jobs are costed at the median. Every number in a proposal carries its q90.
- **Drafts are checked twice before a human sees them.** A coded check rejects any number that is not in the drafter's brief, and the judge reviews the text against the evidence. Each can send the draft back once.
- **Agents stop and ask.** The critic returns `approve`, `revise` or `escalate`. Code overrides it: a plan with a hard-rule violation cannot be approved by the LLM, and after two revisions the run escalates. The drafter refuses to write until the critic has reviewed the current plan.
- **Nothing is dispatched.** Agents write proposals only. Approval is an append-only row written by a human through the CLI, and even then no cluster is touched.
- **The data agent is fenced in.** Its SQL passes a read-only guard that rejects writes and table functions such as `url()` and `file()`.

The rules are in [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). No ClickHouse server is needed for local use.

```bash
uv sync
cp .env.example .env          # fill in the Timestral URL and key at least

uv run carbonsched status     # what is configured, what is loaded
uv run carbonsched ingest     # ~1.4M rows from Energy-Charts; several minutes the first time (rate-limited, then cached)
uv run carbonsched seed-jobs  # the synthetic queue
uv run carbonsched backtest   # 56 held-out days against naive baselines
uv run carbonsched evaluate   # replay the queue on those days
uv run carbonsched solve      # live forecast + schedule, no LLM; saves a pending proposal
```

With `MISTRAL_API_KEY` and the Langfuse keys set:

```bash
uv run carbonsched run "Schedule the current job queue for the next 72 hours."
uv run carbonsched show P-xxxxxxxx
uv run carbonsched approve P-xxxxxxxx --by "your name"
uv run carbonsched runs       # tokens and LLM time per run, from ClickHouse
uv run carbonsched judge      # re-score the latest recommendation (also runs at the end of `run`)
uv run carbonsched judge-check  # test the judge on a corrupted copy
uv run carbonsched ui         # dashboard
uv run carbonsched demo       # live-demo scenario: an urgent job lands
```

Other commands: `forecast`, `forecast-sql` (Timestral through ClickHouse `url()`), `coverage`, `proposals`, `reject`, `sql "<select>"`. Run the tests with `uv run pytest`.

To use ClickHouse Cloud or a server instead of the embedded engine, set `CLICKHOUSE_HOST` and the related variables in `.env`. ClickHouse Cloud answers on port 443 as well as 8443; use 443 on networks that block 8443.

## What is stored in ClickHouse

| Table | Holds |
| --- | --- |
| `grid_raw`, `grid_hourly` | Source data at 15-minute or hourly steps, and the hourly resample built in SQL |
| `forecasts` | Every forecast, live and backtest, with `made_at`, `origin_ts`, `model` and context length |
| `backtest_scores` | MAE, weighted quantile loss and coverage per series and horizon, next to both baselines |
| `jobs`, `regions` | The queue, and GPU capacity per region |
| `schedule_proposals`, `schedule_items` | Each proposal, its text, the critic's verdict and one row per job with q50 and q90 |
| `approvals` | Human decisions, append-only |
| `judge_scores` | LLM-judge and coded scores per recommendation, one row per criterion |
| `agent_outputs` | Every agent message, tool call and tool result, with tokens, latency and trace id |
| `decision_eval` | The decision log: realized cost and emissions of each replayed schedule against the three references |

## Data, and what is synthetic

- **Real:** day-ahead prices per bidding zone and carbon intensity per country from the [Energy-Charts API](https://api.energy-charts.info) (Fraunhofer ISE, CC BY 4.0), from January 2025 to today.
- **Synthetic:** the job queue ([jobs.py](src/carbonsched/jobs.py)), GPU capacity per region ([regions.py](src/carbonsched/regions.py)), power draw per GPU (0.45 kW), the data-transfer fee (EUR 0.02 per GB) and the internal carbon price (EUR 100 per tonne).

## Known limits

- **Denmark is excluded.** Its carbon series stopped updating at the source at the end of 2025, and recent requests return HTTP 500. Stale series are skipped automatically, leaving 14 usable regions.
- **29 series is few.** Generation by source per country would add a few hundred more and could feed Timestral as covariates; neither is done.
- **One price zone per country.** Sweden, Norway, Denmark and Italy have several bidding zones; one was picked for each.
- **No covariates.** Timestral gets each series' own history only.
- **Jobs do not migrate.** A job runs in one region. Pausable jobs can split across hours but not across countries.
- **The solver is greedy**, in priority order against shared capacity. It is not a global optimum.
- **Cost per run uses list prices**, in USD per million tokens, read from Mistral's docs on December 5, 2026: Large 4 at 0.70 in and 2.10 out, and the Small 4 price (0.15 and 0.60) for the sub-agent model. Override them in `.env`. Cached-input discounts are ignored, so the figure is an upper bound.
- **Calling Timestral from SQL** puts the API key in the statement, so it reaches the server's query log. Use a named collection on a shared server.
