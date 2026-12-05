-- All tables live in the database named by CLICKHOUSE_DATABASE.
-- Statements are separated by a line holding only ';'.

CREATE TABLE IF NOT EXISTS grid_raw
(
    region      LowCardinality(String),
    metric      LowCardinality(String),   -- 'price_eur_mwh' | 'carbon_g_kwh'
    ts          DateTime('UTC'),
    value       Nullable(Float64),
    source      LowCardinality(String),
    ingested_at DateTime('UTC') DEFAULT now()
)
ENGINE = ReplacingMergeTree(ingested_at)
ORDER BY (region, metric, ts)
;
-- Hourly means, rebuilt from grid_raw after every ingest (sources mix 15-minute and hourly steps).
CREATE TABLE IF NOT EXISTS grid_hourly
(
    region LowCardinality(String),
    metric LowCardinality(String),
    ts     DateTime('UTC'),
    value  Float64
)
ENGINE = MergeTree
ORDER BY (region, metric, ts)
;
-- Every forecast, live or backtest, with when it was made and which model made it.
CREATE TABLE IF NOT EXISTS forecasts
(
    kind        LowCardinality(String),   -- 'live' | 'sql' (made via url()) | 'backtest'
    run_id      String,
    made_at     DateTime('UTC'),          -- wall-clock time of the Timestral call
    origin_ts   DateTime('UTC'),          -- first forecast hour; history ends one hour earlier
    region      LowCardinality(String),
    metric      LowCardinality(String),
    ts          DateTime('UTC'),
    step        UInt16,
    q10         Float64,
    q50         Float64,
    q90         Float64,
    model       LowCardinality(String),
    context_len UInt32
)
ENGINE = ReplacingMergeTree(made_at)
-- run_id is in the key so a later run never overwrites an earlier one: every forecast stays auditable.
ORDER BY (kind, model, region, metric, origin_ts, run_id, ts)
;
CREATE TABLE IF NOT EXISTS backtest_scores
(
    scored_at   DateTime('UTC'),
    model       LowCardinality(String),
    region      LowCardinality(String),
    metric      LowCardinality(String),
    horizon     LowCardinality(String),   -- '1-24h' | '25-48h' | '49-72h'
    n           UInt64,
    mae         Float64,
    mae_naive_24h  Float64,
    mae_naive_168h Float64,
    wql         Float64,                  -- weighted quantile loss over q10/q50/q90
    coverage_80 Float64                   -- share of actuals inside [q10, q90]; 0.80 is ideal
)
ENGINE = MergeTree
ORDER BY (scored_at, model, region, metric, horizon)
;
-- Synthetic job queue. Deadlines are relative to the scheduling time.
CREATE TABLE IF NOT EXISTS jobs
(
    job_id          String,
    name            String,
    team            LowCardinality(String),
    kind            LowCardinality(String),  -- 'training' | 'batch_inference' | 'online_inference'
    priority        UInt8,                   -- 1 = highest
    duration_h      UInt16,
    deadline_h      UInt16,                  -- must finish within this many hours of scheduling time
    gpus            UInt16,
    power_kw        Float64,                 -- total draw while running, cooling included
    pausable        UInt8,
    customer_facing UInt8,
    home_region     LowCardinality(String),
    allowed_regions Array(String),
    dataset_gb      Float64
)
ENGINE = ReplacingMergeTree
ORDER BY job_id
;
CREATE TABLE IF NOT EXISTS schedule_proposals
(
    proposal_id   String,
    created_at    DateTime('UTC'),
    origin_ts     DateTime('UTC'),
    forecast_run_id String,
    carbon_price_eur_t Float64,
    created_by    LowCardinality(String),    -- 'solver' | 'agents'
    trace_id      String,
    prescription  String,                    -- operator-facing text written by the drafter
    critic_verdict String,
    totals        String                     -- JSON
)
ENGINE = MergeTree
ORDER BY (created_at, proposal_id)
;
CREATE TABLE IF NOT EXISTS schedule_items
(
    proposal_id   String,
    job_id        String,
    action        LowCardinality(String),    -- 'run_now' | 'defer' | 'move' | 'move_and_defer' | 'unschedulable'
    region        LowCardinality(String),
    start_ts      DateTime('UTC'),
    end_ts        DateTime('UTC'),
    hours         Array(DateTime('UTC')),
    risk_quantile LowCardinality(String),    -- quantile the job was costed at: 'q50' | 'q90'
    cost_q50      Float64,
    cost_q90      Float64,
    kg_q50        Float64,
    kg_q90        Float64,
    transfer_eur  Float64,
    base_cost_q50 Float64,                   -- "start now in the home region"
    base_kg_q50   Float64,
    saving_pct_q50 Float64,                  -- objective saving, plan and baseline both at q50
    saving_pct_q90 Float64,                  -- plan at q90 against baseline at q50
    reason        String
)
ENGINE = MergeTree
ORDER BY (proposal_id, job_id)
;
-- Append-only human decisions. A proposal with no row here is pending.
CREATE TABLE IF NOT EXISTS approvals
(
    proposal_id String,
    decision    LowCardinality(String),      -- 'approved' | 'rejected'
    decided_by  String,
    decided_at  DateTime('UTC'),
    note        String
)
ENGINE = MergeTree
ORDER BY (proposal_id, decided_at)
;
-- Every agent message, tool call and tool result.
CREATE TABLE IF NOT EXISTS agent_outputs
(
    run_id     String,
    seq        UInt32,
    ts         DateTime64(3, 'UTC'),
    agent      LowCardinality(String),
    kind       LowCardinality(String),       -- 'message' | 'tool_call' | 'tool_result' | 'final'
    name       String,
    content    String,
    model      LowCardinality(String),
    tokens_in  UInt32,
    tokens_out UInt32,
    latency_ms UInt32,
    trace_id   String
)
ENGINE = MergeTree
ORDER BY (run_id, seq)
;
-- Decision log: what each schedule really cost once actuals were in, against two references.
CREATE TABLE IF NOT EXISTS decision_eval
(
    eval_id      String,
    evaluated_at DateTime('UTC'),
    origin_ts    DateTime('UTC'),
    job_id       String,
    action       LowCardinality(String),
    region       LowCardinality(String),
    start_ts     DateTime('UTC'),
    plan_cost    Float64,   -- realized EUR, transfer fee included
    plan_kg      Float64,
    now_cost     Float64,   -- realized, "start now in the home region"
    now_kg       Float64,
    oracle_cost  Float64,   -- realized, same solver given the actuals as its forecast
    oracle_kg    Float64,
    static_cost  Float64,   -- realized, same solver given each region's trailing 7-day mean (no forecast)
    static_kg    Float64,
    carbon_price_eur_t Float64
)
ENGINE = MergeTree
ORDER BY (eval_id, origin_ts, job_id)
;
-- Where jobs can run. Capacity is synthetic. Reloaded from regions.py at start-up.
CREATE TABLE IF NOT EXISTS regions
(
    region       LowCardinality(String),
    country      LowCardinality(String),
    bidding_zone LowCardinality(String),
    gpus         UInt32
)
ENGINE = ReplacingMergeTree
ORDER BY region
;
-- LLM-judge and coded scores for each drafted recommendation. One row per criterion.
CREATE TABLE IF NOT EXISTS judge_scores
(
    judged_at   DateTime('UTC'),
    proposal_id String,
    judge_model LowCardinality(String),      -- model id, or 'code' for the coded number check
    criterion   LowCardinality(String),
    score       Float64,                     -- 1 (poor) to 5 (excellent); 'number_grounding' is a 0-1 share
    rationale   String,
    trace_id    String
)
ENGINE = MergeTree
ORDER BY (proposal_id, judged_at, criterion)
