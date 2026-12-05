"""Command line entry point: `carbonsched --help`."""

from __future__ import annotations

import json

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from . import tracing
from .config import settings
from .db import get_db

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__, pretty_exceptions_show_locals=False)
console = Console()


def _show(df: pd.DataFrame, title: str = "") -> None:
    table = Table(title=title or None, show_lines=False)
    for col in df.columns:
        table.add_column(str(col))
    for row in df.itertuples(index=False):
        table.add_row(*[f"{v:%Y-%m-%d %H:%M}" if isinstance(v, pd.Timestamp) else str(v) for v in row])
    console.print(table)


def _items(db, pid: str, title: str) -> None:
    from . import proposals

    df = proposals.items(db, pid)
    _show(df.drop(columns=["reason"]), title)
    for row in df.itertuples(index=False):
        console.print(f"  [bold]{row.job_id}[/bold] {row.reason}")


def _kv(d: dict, title: str = "") -> None:
    _show(pd.DataFrame({"metric": list(d.keys()), "value": list(d.values())}), title)


@app.command()
def status() -> None:
    """Show which services are configured and how much data is loaded."""
    db = get_db()
    counts = {t: int(db.query_df(f"SELECT count() AS n FROM {t}")["n"][0])
              for t in ("grid_raw", "grid_hourly", "forecasts", "backtest_scores", "jobs",
                        "schedule_proposals", "approvals", "agent_outputs", "decision_eval")}
    _kv({"clickhouse": f"{db.backend} ({settings.ch_host or '.local/chdb'})",
         "timestral": "configured" if settings.timestral_api_key else "MISSING",
         "mistral": "configured" if settings.mistral_api_key else "MISSING (needed for `run`)",
         "langfuse": "configured" if tracing.ENABLED else "MISSING (runs are not traced)",
         **{f"rows in {k}": v for k, v in counts.items()}})


@app.command()
def ingest(start_year: int = 2025) -> None:
    """Load prices and carbon intensity for every region from Energy-Charts."""
    from . import ingest as ing

    db = get_db()
    ing.ingest(db, start_year=start_year)
    _show(db.query_df(ing.COVERAGE_SQL), "Hourly coverage")


@app.command()
def coverage() -> None:
    """Show first and last hour, gaps and value range per series."""
    from .ingest import COVERAGE_SQL

    _show(get_db().query_df(COVERAGE_SQL), "Hourly coverage")


@app.command("seed-jobs")
def seed_jobs() -> None:
    """Load the synthetic job queue."""
    from . import jobs

    db = get_db()
    jobs.seed(db)
    _show(jobs.load(db), "Job queue (synthetic)")


@app.command()
def forecast() -> None:
    """Run a live Timestral forecast for the next 72 hours and store it."""
    from .forecast import live_forecast

    with tracing.observation("cli.forecast"):
        _kv(live_forecast(get_db()), "Live forecast")
    tracing.flush()


@app.command("forecast-sql")
def forecast_sql(region: str = "FR", metric: str = "carbon_g_kwh") -> None:
    """Forecast one series from inside ClickHouse: url() calls Timestral and INSERTs the result."""
    from .forecast import sql_forecast

    out = sql_forecast(get_db(), region, metric)
    rows = out.pop("first_rows")
    _kv(out, "Timestral called from SQL")
    _show(rows, "First forecast hours")


@app.command()
def backtest(days: int = 56, score_only: bool = False) -> None:
    """Forecast held-out days with Timestral and score them against naive baselines."""
    from . import backtest as bt

    db = get_db()
    with tracing.observation("cli.backtest", input={"days": days}) as obs:
        table = bt.score(db) if score_only else bt.run(db, days)
        obs.update(output=table.to_dict("records"))
        for row in table.itertuples(index=False):
            tracing.score_trace(f"backtest_mae_vs_naive24_pct/{row.metric}/{row.horizon}",
                                float(row.pct_better_than_naive_24h))
            tracing.score_trace(f"backtest_coverage_80/{row.metric}/{row.horizon}", float(row.coverage_80))
    _kv(bt.window(db), "Backtest window")
    _show(table, "Timestral against naive baselines (MAE; coverage_80 should be near 0.80)")
    tracing.flush()


@app.command()
def evaluate(carbon_price: float = 100.0, min_saving_pct: float = 3.0) -> None:
    """Replay the queue on every backtest day and compare with 'start now' and a perfect-foresight oracle."""
    from . import evaluate as ev

    db = get_db()
    with tracing.observation("cli.evaluate", input={"carbon_price": carbon_price}) as obs:
        result = ev.replay(db, carbon_price_eur_t=carbon_price, min_saving_pct=min_saving_pct)
        obs.update(output=result)
        for key in ("cost_saving_pct", "co2_saving_pct", "pct_of_oracle_gain_captured", "runbook_violations"):
            if result.get(key) is not None:
                tracing.score_trace(f"replay_{key}", float(result[key]))
    _kv(result, "Decision eval (realized, against 'start now at home')")
    _show(ev.by_job(db, result["eval_id"]), "Per job")
    tracing.flush()


@app.command()
def solve(carbon_price: float = 100.0, min_saving_pct: float = 3.0, save: bool = True) -> None:
    """Solver only, no LLM: forecast, schedule the queue and save a pending proposal."""
    from . import jobs, proposals, scheduler
    from .forecast import curves, live_forecast

    db = get_db()
    fc = live_forecast(db)
    origin = pd.Timestamp(fc["origin_ts"])
    queue = jobs.load(db)
    items = scheduler.solve(curves(db, origin, "live", run_id=fc["run_id"]), queue, carbon_price, min_saving_pct)
    problems = scheduler.check(items, queue)
    if save:
        pid = proposals.save(db, items, origin, fc["run_id"], carbon_price, "solver")
        _items(db, pid, f"Proposal {pid} (pending approval)")
    _kv(scheduler.totals(items), "Totals")
    console.print("Hard checks: " + ("all passed" if not problems else "; ".join(problems)))


@app.command()
def run(question: str = typer.Argument("Schedule the current job queue for the next 72 hours.")) -> None:
    """Full agent run: orchestrator, data agent, forecast, solver, critic, drafter."""
    from .agents import run_orchestrator
    from .llm import MistralLLM

    if not tracing.ENABLED:
        console.print("[yellow]Langfuse keys are not set: this run will not be traced.[/yellow]")
    result = run_orchestrator(get_db(), MistralLLM(), question)
    tracing.flush()
    console.rule("Orchestrator")
    console.print(result.pop("final"))
    _kv(result, "Run")
    if result["proposal_id"]:
        console.print(f"\nReview it:  carbonsched show {result['proposal_id']}\n"
                      f"Approve it: carbonsched approve {result['proposal_id']} --by <your name>")


@app.command("proposals")
def list_proposals() -> None:
    """List recent proposals and their approval status."""
    from .proposals import LIST_SQL

    _show(get_db().query_df(LIST_SQL), "Proposals")


@app.command()
def show(proposal_id: str) -> None:
    """Show one proposal: the drafted text, the totals and every job."""
    from . import proposals

    db = get_db()
    head = proposals.header(db, proposal_id)
    if not head:
        raise typer.BadParameter(f"Unknown proposal {proposal_id}")
    if head["prescription"]:
        console.rule("Prescription")
        console.print(head["prescription"])
    _kv(json.loads(head["totals"]), "Totals")
    _items(db, proposal_id, f"Proposal {proposal_id}")


@app.command()
def approve(proposal_id: str, by: str = typer.Option(..., help="Who approves"), note: str = "") -> None:
    """Human approval. Records the decision; nothing is dispatched."""
    from . import proposals

    proposals.decide(get_db(), proposal_id, "approved", by, note)
    console.print(f"{proposal_id} approved by {by}. No job was dispatched: this project stops at the decision.")


@app.command()
def reject(proposal_id: str, by: str = typer.Option(..., help="Who rejects"), note: str = "") -> None:
    """Human rejection."""
    from . import proposals

    proposals.decide(get_db(), proposal_id, "rejected", by, note)
    console.print(f"{proposal_id} rejected by {by}.")


@app.command()
def runs() -> None:
    """Tokens and LLM time per agent run, from ClickHouse."""
    from .agents import COST_SQL

    _show(get_db().query_df(COST_SQL), "Agent runs")


@app.command()
def sql(query: str) -> None:
    """Run a read-only query against the project database."""
    from .db import guard_read_only

    _show(get_db().query_df(guard_read_only(query)))


def main() -> None:
    app()
