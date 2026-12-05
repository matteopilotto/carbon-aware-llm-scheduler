"""Streamlit dashboard: the proposal a human approves, with its uncertainty and the measured evidence beside it.

Run with:  uv run streamlit run src/carbonsched/dashboard.py

Approving or rejecting here writes one row to `approvals`. Nothing is dispatched to a cluster.
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from carbonsched import agents, backtest, evaluate, jobs, proposals, scheduler, tracing
from carbonsched.config import HORIZON_H, settings
from carbonsched.db import get_db, to_utc
from carbonsched.forecast import curves, live_forecast
from carbonsched.regions import CAPACITY, REGIONS

# One palette for the whole app.
INK = "#1f2933"
MUTED = "#6b7280"
GRID = "#e5e7eb"
ACCENT = "#0f766e"       # Timestral / the plan / the median forecast
BAND = "rgba(15, 118, 110, 0.18)"
PUBLISHED = "#b45309"    # values already published at forecast time
DEADLINE = "#be123c"
BASE_1 = "#9ca3af"       # naive 24h
BASE_2 = "#cbd5e1"       # naive 168h
REGION_COLOURS = ["#0f766e", "#b45309", "#1d4ed8", "#a21caf", "#4d7c0f", "#be123c", "#0369a1", "#7c3aed",
                  "#a16207", "#047857", "#9f1239", "#334155", "#c2410c", "#4338ca", "#db2777"]
REGION_COLOUR = {r.code: REGION_COLOURS[i % len(REGION_COLOURS)] for i, r in enumerate(REGIONS)}

METRIC_LABEL = {"price_eur_mwh": "Day-ahead price", "carbon_g_kwh": "Carbon intensity"}
METRIC_UNIT = {"price_eur_mwh": "EUR/MWh", "carbon_g_kwh": "gCO2eq/kWh"}
ACTION_LABEL = {"run_now": "Run now", "defer": "Defer", "move": "Move", "move_and_defer": "Move and defer",
                "unschedulable": "Unschedulable"}
# Replayed schedules: (column prefix, label, colour, dash, marker symbol). Never told apart by colour alone.
SCHEDULES = [
    ("now", "Start now, at home", MUTED, "dot", "x"),
    ("static", "No forecast: solver on 7-day mean", PUBLISHED, "dash", "square"),
    ("plan", "Timestral forecast + solver", ACCENT, "solid", "circle"),
    ("oracle", "Perfect foresight + solver", "#1d4ed8", "dashdot", "diamond"),
]
PAGES = ["Proposal", "Forecast", "Evidence", "Agent runs"]
TTL = 60


# ---------------------------------------------------------------- data access

@st.cache_resource(show_spinner="Connecting to ClickHouse")
def database():
    return get_db()


@st.cache_data(ttl=TTL, show_spinner=False)
def query(sql: str) -> pd.DataFrame:
    return database().query_df(sql)


def select(sql: str, columns: list[str]) -> pd.DataFrame:
    """A cached read. An empty result always carries the expected columns."""
    df = query(sql)
    return pd.DataFrame(columns=columns) if df.empty else df


@st.cache_data(ttl=TTL, show_spinner=False)
def job_queue() -> pd.DataFrame:
    return jobs.load(database())


@st.cache_data(ttl=TTL, show_spinner=False)
def backtest_summary() -> pd.DataFrame:
    return backtest.summary(database())


@st.cache_data(ttl=TTL, show_spinner=False)
def backtest_window() -> dict:
    return backtest.window(database())


@st.cache_data(ttl=TTL, show_spinner=False)
def replay_summary() -> dict:
    return evaluate.summary(database())


@st.cache_data(ttl=TTL, show_spinner=False)
def replay_by_job() -> pd.DataFrame:
    return evaluate.by_job(database())


@st.cache_data(ttl=TTL, show_spinner=False)
def solver_curves(origin_iso: str, run_id: str) -> pd.DataFrame:
    return curves(database(), pd.Timestamp(origin_iso), "live", run_id=run_id)


def safe(value: str) -> str:
    return "".join(ch for ch in str(value) if ch.isalnum() or ch in "-_")


def utc(values) -> pd.Series:
    return pd.to_datetime(values, utc=True)


def naive(values) -> pd.Series:
    """UTC wall-clock without a zone, so Plotly draws UTC whatever the browser's zone is."""
    return pd.to_datetime(values, utc=True).dt.tz_localize(None)


def sql_ts(ts: pd.Timestamp) -> str:
    return f"toDateTime('{ts:%Y-%m-%d %H:%M:%S}', 'UTC')"


def fmt_ts(ts) -> str:
    return "" if pd.isna(ts) else f"{to_utc(ts):%a %d %b %H:%M}"


def md(text: str) -> str:
    return str(text).replace("$", "\\$")


def num(value, digits: int = 2) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{float(value):,.{digits}f}"


# ---------------------------------------------------------------- chart helpers

def style(fig: go.Figure, height: int = 360, title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, title=title or None, font={"color": INK, "size": 13},
        margin={"l": 10, "r": 10, "t": 50 if title else 20, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0}, hoverlabel={"namelength": -1},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def mark_time(fig: go.Figure, ts: pd.Timestamp, label: str) -> None:
    """Vertical marker at a timestamp, labelled in words."""
    x = to_utc(ts).tz_localize(None)
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line={"color": INK, "width": 1, "dash": "dot"})
    fig.add_annotation(x=x, y=1, yref="paper", text=label, showarrow=False, xanchor="left", yanchor="bottom",
                       font={"size": 11, "color": INK})


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def segments(hours) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous blocks (start, end) from a list of hourly timestamps."""
    ts = sorted(pd.Timestamp(h).tz_localize(None) if pd.Timestamp(h).tzinfo is None
                else pd.Timestamp(h).tz_convert("UTC").tz_localize(None) for h in list(hours))
    out: list[list[pd.Timestamp]] = []
    hour = pd.Timedelta(hours=1)
    for t in ts:
        if out and t == out[-1][1]:
            out[-1][1] = t + hour
        else:
            out.append([t, t + hour])
    return [(a, b) for a, b in out]


# ---------------------------------------------------------------- page 1: proposal

def proposal_list() -> pd.DataFrame:
    return select(
        """
        SELECT p.proposal_id AS pid, p.created_at AS created, p.created_by AS author, p.origin_ts AS origin,
               p.critic_verdict AS verdict, p.trace_id AS trace, p.prescription AS body, p.totals AS totals_json,
               p.forecast_run_id AS forecast_run, p.carbon_price_eur_t AS carbon_price
        FROM schedule_proposals AS p ORDER BY p.created_at DESC LIMIT 50
        """,
        ["pid", "created", "author", "origin", "verdict", "trace", "body", "totals_json", "forecast_run",
         "carbon_price"],
    )


def decisions() -> pd.DataFrame:
    df = select(
        "SELECT proposal_id AS pid, decision AS verdict, decided_by AS who, decided_at AS at_ts, note AS remark "
        "FROM approvals ORDER BY decided_at DESC",
        ["pid", "verdict", "who", "at_ts", "remark"],
    )
    return df


def status_of(pid: str, log: pd.DataFrame) -> tuple[str, pd.Series | None]:
    mine = log[log.pid == pid]
    if mine.empty:
        return "pending_approval", None
    return str(mine.iloc[0].verdict), mine.iloc[0]


def badge(label: str, kind: str) -> str:
    colour = {"approved": "green", "approve": "green", "rejected": "red", "pending_approval": "orange",
              "revise": "orange", "escalate": "red"}.get(kind, "gray")
    return f":{colour}-badge[{label}]"


def headline(label: str, unit: str, q50, q90, base, saving) -> None:
    st.caption(label)
    if q50 is None or q90 is None:
        st.markdown("#### n/a")
        st.caption("No totals stored for this proposal.")
        return
    prefix = "EUR " if unit == "EUR" else ""
    suffix = "" if unit == "EUR" else f" {unit}"
    st.markdown(f"#### {prefix}{num(q50)}{suffix} (q90: {num(q90)})")
    parts = [f"Run now at home: {prefix}{num(base)}{suffix} (q50)."]
    if base:
        s50 = saving if saving is not None else 100 * (1 - q50 / base)
        parts.append(f"Saving {num(s50, 1)}% at q50, {num(100 * (1 - q90 / base), 1)}% if q90 happens.")
    st.caption(" ".join(parts))


def gantt(items: pd.DataFrame, origin: pd.Timestamp) -> go.Figure:
    fig = go.Figure()
    labels = [f"{r.job_id}  {r.name}" if r.name else r.job_id for r in items.itertuples()]
    items = items.assign(label=labels)
    seen: set[str] = set()
    for row in items.itertuples():
        segs = segments(row.hours)
        if not segs:
            continue
        fig.add_trace(go.Bar(
            y=[row.label] * len(segs), base=[a for a, _ in segs],
            x=[(b - a) / pd.Timedelta(milliseconds=1) for a, b in segs], orientation="h",
            name=row.region, legendgroup=row.region, showlegend=row.region not in seen,
            marker={"color": REGION_COLOUR.get(row.region, MUTED), "line": {"color": "white", "width": 1}},
            text=[row.region] * len(segs), textposition="inside", insidetextanchor="middle",
            textfont={"color": "white", "size": 11},
            customdata=[[f"{a:%a %d %b %H:%M}", f"{b:%a %d %b %H:%M}", int((b - a) / pd.Timedelta(hours=1))]
                        for a, b in segs],
            hovertemplate=(f"<b>{row.label}</b><br>{ACTION_LABEL.get(row.action, row.action)} in {row.region}<br>"
                           "%{customdata[0]} to %{customdata[1]} UTC (%{customdata[2]} h)<extra></extra>"),
        ))
        seen.add(row.region)
    due = items.dropna(subset=["deadline"])
    if not due.empty:
        fig.add_trace(go.Scatter(
            x=naive(due.deadline), y=due.label, mode="markers", name="Deadline",
            marker={"symbol": "line-ns", "size": 22, "color": DEADLINE, "line": {"width": 3, "color": DEADLINE}},
            hovertemplate="<b>%{y}</b><br>Deadline %{x|%a %d %b %H:%M} UTC<extra></extra>",
        ))
    style(fig, height=110 + 34 * len(items))
    start = to_utc(origin).tz_localize(None)
    fig.update_layout(barmode="overlay", bargap=0.25, legend_title_text="Region (also written on each bar)",
                      legend={"y": 1.07}, margin={"t": 60})
    fig.update_xaxes(type="date", title_text="Time (UTC)", tickformat="%a %d %b<br>%H:%M",
                     range=[start - pd.Timedelta(hours=2), start + pd.Timedelta(hours=HORIZON_H + 3)])
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], title_text="")
    mark_time(fig, origin, "Scheduling time")
    return fig


def judge_panel(pid: str) -> None:
    df = select(
        f"""
        SELECT criterion, score, rationale, judge_model, judged_at, trace_id FROM judge_scores
        WHERE proposal_id = '{safe(pid)}' ORDER BY judged_at DESC LIMIT 1 BY criterion
        """,
        ["criterion", "score", "rationale", "judge_model", "judged_at", "trace_id"],
    )
    st.markdown("**LLM-judge scores**")
    if df.empty:
        st.caption("This proposal has not been scored by a judge.")
        return
    grounding = df.criterion == "number_grounding"
    df = df.assign(
        shown=[f"{100 * s:.1f}% of cited numbers found in the evidence" if g else f"{s:g} / 5"
               for s, g in zip(df.score, grounding)],
        share=[float(s) if g else float(s) / 5 for s, g in zip(df.score, grounding)],
    )
    df = df.sort_values("criterion", key=lambda c: c.map(lambda v: (v != "overall", v)))
    st.dataframe(
        df[["criterion", "shown", "share", "judge_model", "rationale"]], hide_index=True, width="stretch",
        column_config={
            "criterion": "Criterion", "shown": "Score", "judge_model": "Judge",
            "share": st.column_config.ProgressColumn("Share of maximum", min_value=0.0, max_value=1.0,
                                                     format="percent"),
            "rationale": st.column_config.TextColumn("Rationale", width="large"),
        },
    )
    st.caption(f"Latest judging per criterion, {fmt_ts(utc(df.judged_at).max())} UTC. Scores are 1 (poor) to 5 "
               "(excellent); number_grounding is a share from 0 to 1. A judge named `code` is a coded check, "
               "not an LLM.")


def decision_panel(pid: str, status: str, last: pd.Series | None) -> None:
    st.markdown("**Human decision**")
    if last is not None:
        note = f" Note: {md(last.remark)}" if last.remark else ""
        st.markdown(f"{badge(status, status)} by **{md(last.who)}** on {fmt_ts(last.at_ts)} UTC.{note}")
    else:
        st.markdown(f"{badge('pending_approval', 'pending_approval')} No human has decided yet.")
    st.info("Approving or rejecting only records a decision in ClickHouse (table `approvals`, append-only). "
            "No job is dispatched to any cluster.")
    box = st.container() if last is None else st.expander("Record a new decision (the latest one counts)")
    with box, st.form(f"decide-{pid}", border=False):
        who = st.text_input("Your name (required)", key=f"who-{pid}")
        note = st.text_area("Note (optional)", key=f"note-{pid}", height=68)
        left, right = st.columns(2)
        approve = left.form_submit_button("Approve", width="stretch")
        reject = right.form_submit_button("Reject", width="stretch")
    if approve or reject:
        if not who.strip():
            st.warning("Enter your name to record a decision.")
            return
        verdict = "approved" if approve else "rejected"
        try:
            proposals.decide(database(), pid, verdict, who.strip(), note.strip())
        except Exception as exc:  # noqa: BLE001  (shown to the user, never a traceback)
            st.error(f"The decision was not recorded: {exc}")
            return
        st.cache_data.clear()
        st.session_state["flash"] = f"{pid} {verdict} by {who.strip()}. Decision recorded; no job was dispatched."
        st.rerun()


def page_proposal() -> None:
    st.title("Schedule proposal")
    plist = proposal_list()
    if plist.empty:
        st.info("No proposal yet. Run `carbonsched solve` or `carbonsched run` to create one.")
        return
    log = decisions()
    ids = plist.pid.tolist()
    by_agents = plist[plist.author == "agents"]
    default = by_agents.pid.iloc[0] if len(by_agents) else ids[0]
    wanted = st.session_state.pop("pick_next", None)
    if wanted in ids:
        st.session_state["pick"] = wanted
    if st.session_state.get("pick") not in ids:
        st.session_state["pick"] = default
    rows = plist.set_index("pid")

    def option(p: str) -> str:
        r = rows.loc[p]
        critic = f", critic: {r.verdict}" if r.verdict else ""
        return f"{p} | by {r.author} | {fmt_ts(r.created)} UTC{critic} | {status_of(p, log)[0]}"

    pid = st.selectbox("Proposal", ids, format_func=option, key="pick")
    head = rows.loc[pid]
    origin = to_utc(head.origin)
    status, last = status_of(pid, log)
    try:
        totals = json.loads(head.totals_json or "{}")
    except ValueError:
        totals = {}

    st.markdown(
        f"Status {badge(status, status)} &nbsp; Critic verdict "
        f"{badge(head.verdict, head.verdict) if head.verdict else badge('none (solver only, no critic)', '')} &nbsp; "
        f"Written by **{head.author}** &nbsp; Scheduling time **{fmt_ts(origin)} UTC**, next {HORIZON_H} hours &nbsp; "
        f"Carbon price **EUR {num(head.carbon_price, 0)}/t**"
    )

    c1, c2, c3 = st.columns([3, 3, 2])
    with c1.container(border=True):
        headline("Electricity cost, forecast median (q50) and pessimistic case (q90)", "EUR",
                 totals.get("cost_eur_q50"), totals.get("cost_eur_q90"), totals.get("run_now_cost_eur_q50"),
                 totals.get("cost_saving_pct_q50"))
    with c2.container(border=True):
        headline("Emissions, forecast median (q50) and pessimistic case (q90)", "kg CO2eq",
                 totals.get("kg_co2_q50"), totals.get("kg_co2_q90"), totals.get("run_now_kg_co2_q50"),
                 totals.get("co2_saving_pct_q50"))
    with c3.container(border=True):
        st.caption("Jobs")
        st.markdown(f"#### {totals.get('jobs', 'n/a')} jobs, {totals.get('unschedulable', 0)} unschedulable")
        actions = totals.get("by_action") or {}
        st.caption(", ".join(f"{ACTION_LABEL.get(k, k)}: {v}" for k, v in actions.items()) or "No breakdown stored.")

    replay = replay_summary()
    scores = backtest_summary()
    if replay:
        cover = ""
        if not scores.empty:
            held = 100 * (scores.coverage_80 * scores.points).sum() / scores.points.sum()
            cover = (f" Forecast 80% interval held {held:.0f}% of actuals in the backtest, so the q90 figures are "
                     "slightly optimistic.")
        st.markdown(
            f"**Measured, not forecast:** the same solver replayed on {replay['origins']:.0f} past days and costed "
            f"with what really happened saved **{num(replay['cost_saving_pct'], 1)}%** of cost against run-now "
            f"(10th to 90th percentile of days: {num(replay['cost_saving_pct_p10'], 1)}% to "
            f"{num(replay['cost_saving_pct_p90'], 1)}%) "
            f"and **{num(replay['co2_saving_pct'], 1)}%** of emissions ({num(replay['co2_saving_pct_p10'], 1)}% to "
            f"{num(replay['co2_saving_pct_p90'], 1)}%).{cover} Details on the Evidence page."
        )

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.markdown("**Drafted recommendation**")
        if head.body:
            # Keep the drafter's line breaks: one job per line reads far better than a wall of text.
            st.markdown("\n".join(line if line.lstrip().startswith("|") else line + "  "
                                  for line in md(head.body).splitlines()))
        else:
            st.caption("No text: this proposal came from the solver alone, without the drafter agent.")
    with right:
        with st.container(border=True):
            decision_panel(pid, status, last)
        with st.container(border=True):
            judge_panel(pid)
        if head.trace:
            url = tracing.trace_url(head.trace)
            if url:
                st.link_button("Open the Langfuse trace of this run", url)
            else:
                st.caption(f"Langfuse is not configured. Trace id: {head.trace}")

    items = select(
        f"SELECT * FROM schedule_items WHERE proposal_id = '{safe(pid)}' ORDER BY job_id",
        proposals.ITEM_COLUMNS,
    )
    if items.empty:
        st.info("This proposal has no schedule items.")
        return
    queue = job_queue()
    items = items.merge(queue[["job_id", "name", "priority", "deadline_h", "pausable"]], on="job_id", how="left")
    items["name"] = items["name"].fillna("")
    items["deadline"] = origin + pd.to_timedelta(items.deadline_h.astype(float), unit="h")

    st.subheader("Timeline")
    show(gantt(items, origin))
    st.caption("One row per job, bars are scheduled hours (UTC), coloured and labelled by region. Pausable jobs can "
               "have several bars. The vertical tick is the job's deadline: scheduling time plus the job's deadline "
               "in hours from the `jobs` table.")

    st.subheader("Per job: median, q90 and the reason")
    track = replay_by_job()
    if not track.empty:
        items = items.merge(track[["job_id", "origins", "times_worse_than_now"]], on="job_id", how="left")
    else:
        items = items.assign(origins=float("nan"), times_worse_than_now=float("nan"))
    placed = items.action != "unschedulable"
    table = pd.DataFrame({
        "Job": items.job_id, "Name": items.name,
        "Action": items.action.map(lambda a: ACTION_LABEL.get(a, a)), "Region": items.region,
        "Start (UTC)": [fmt_ts(t) if ok else "" for t, ok in zip(items.start_ts, placed)],
        "End (UTC)": [fmt_ts(t) if ok else "" for t, ok in zip(items.end_ts, placed)],
        "Deadline (UTC)": items.deadline.map(fmt_ts),
        "Costed at": items.risk_quantile,
        "Cost q50 (EUR)": items.cost_q50, "Cost q90 (EUR)": items.cost_q90, "Run-now cost (EUR)": items.base_cost_q50,
        "CO2 q50 (kg)": items.kg_q50, "CO2 q90 (kg)": items.kg_q90, "Run-now CO2 (kg)": items.base_kg_q50,
        "Saving at q50 (%)": items.saving_pct_q50, "Saving at q90 (%)": items.saving_pct_q90,
        "Range": ["wide: q90 cost over 1.5x q50 (rule 6)" if q50 > 0 and q90 > 1.5 * q50 else "narrow"
                  for q50, q90 in zip(items.cost_q50, items.cost_q90)],
        "Replay: days worse than run-now": [
            "no replay" if pd.isna(n) else f"{int(w)} of {int(n)}"
            for w, n in zip(items.times_worse_than_now, items.origins)],
        "Reason": items.reason,
    })
    money = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(
        table, hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3,
        column_config={c: money for c in table.columns if c.endswith(("(EUR)", "(kg)"))}
        | {"Saving at q50 (%)": st.column_config.NumberColumn(format="%.1f"),
           "Saving at q90 (%)": st.column_config.NumberColumn(format="%.1f"),
           "Reason": st.column_config.TextColumn(width="large")},
    )
    st.caption("Cost includes the data-transfer fee when a job leaves its home region. Saving is on cost plus carbon "
               "at the carbon price above, against starting now at home (both at q50; the q90 column puts the plan "
               "at q90). "
               "The replay column counts past days on which this job's plan turned out worse than starting now.")


# ---------------------------------------------------------------- page 2: forecast

def forecast_chart(region: str, metric: str, fc: pd.DataFrame, actual: pd.DataFrame, origin: pd.Timestamp) -> go.Figure:
    unit = METRIC_UNIT[metric]
    f = fc[(fc.region == region) & (fc.metric == metric)].sort_values("ts")
    a = actual[actual.metric == metric].sort_values("ts")
    before, after = a[a.ts < origin], a[a.ts >= origin]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=naive(before.ts), y=before.value, mode="lines", name="Actual (history)",
                             line={"color": MUTED, "width": 1.5},
                             hovertemplate="%{x|%a %d %b %H:%M} UTC<br>actual %{y:.1f} " + unit + "<extra></extra>"))
    if not after.empty:
        name = "Published day-ahead price (known, not forecast)" if metric == "price_eur_mwh" else "Actual after origin"
        fig.add_trace(go.Scatter(x=naive(after.ts), y=after.value, mode="lines+markers", name=name,
                                 line={"color": PUBLISHED, "width": 2}, marker={"size": 4, "symbol": "square"},
                                 hovertemplate="%{x|%a %d %b %H:%M} UTC<br>published %{y:.1f} " + unit
                                 + "<extra></extra>"))
    if not f.empty:
        x = naive(f.ts)
        fig.add_trace(go.Scatter(x=x, y=f.q10, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=f.q90, mode="lines", line={"width": 0}, fill="tonexty", fillcolor=BAND,
                                 name="Timestral q10 to q90 (80% interval)", customdata=f.q10,
                                 hovertemplate="q10 %{customdata:.1f}, q90 %{y:.1f} " + unit + "<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=f.q50, mode="lines", name="Timestral q50 (median)",
                                 line={"color": ACCENT, "width": 2.5},
                                 hovertemplate="%{x|%a %d %b %H:%M} UTC<br>q50 %{y:.1f} " + unit + "<extra></extra>"))
    style(fig, height=340, title=f"{METRIC_LABEL[metric]}, {region}")
    fig.update_layout(hovermode="x unified", legend={"y": -0.32, "yanchor": "top"})
    fig.update_xaxes(title_text="Time (UTC)")
    fig.update_yaxes(title_text=unit)
    mark_time(fig, origin, "Forecast origin")
    return fig


def page_forecast() -> None:
    st.title("Forecast")
    latest = select(
        "SELECT run_id AS run, origin_ts AS origin, model AS model_name, made_at AS made FROM forecasts "
        "WHERE kind = 'live' ORDER BY made_at DESC LIMIT 1",
        ["run", "origin", "model_name", "made"],
    )
    if latest.empty:
        st.info("No live forecast yet. Run `carbonsched forecast` or `carbonsched solve`.")
        return
    run, origin = str(latest.run[0]), to_utc(latest.origin[0])
    fc = select(
        f"SELECT region, metric, ts, q10, q50, q90 FROM forecasts FINAL WHERE kind = 'live' AND run_id = '{safe(run)}'",
        ["region", "metric", "ts", "q10", "q50", "q90"],
    )
    if fc.empty:
        st.info("The latest live forecast has no rows.")
        return
    fc["ts"] = utc(fc.ts)
    st.markdown(
        f"Latest live forecast: run `{run}`, model **{latest.model_name[0]}**, origin **{fmt_ts(origin)} UTC**, made "
        f"{fmt_ts(latest.made[0])} UTC, {fc.groupby(['region', 'metric']).ngroups} series, hourly, up to {HORIZON_H} "
        "hours ahead. The shaded band is q10 to q90: Timestral expects 8 in 10 actual values inside it."
    )
    regions = sorted(fc.region.unique())
    region = st.selectbox("Region", regions, index=regions.index("FR") if "FR" in regions else 0, key="region")
    start = origin - pd.Timedelta(days=5)
    actual = select(
        f"SELECT metric, ts, value FROM grid_hourly WHERE region = '{safe(region)}' AND ts >= {sql_ts(start)} "
        "ORDER BY ts",
        ["metric", "ts", "value"],
    )
    actual["ts"] = utc(actual.ts)
    for metric in ("price_eur_mwh", "carbon_g_kwh"):
        if fc[(fc.region == region) & (fc.metric == metric)].empty and actual[actual.metric == metric].empty:
            st.info(f"No {METRIC_LABEL[metric].lower()} data for {region}.")
            continue
        show(forecast_chart(region, metric, fc, actual, origin))
        f = fc[(fc.region == region) & (fc.metric == metric)]
        if f.empty:
            st.caption(f"No {METRIC_LABEL[metric].lower()} forecast for {region}: the series was stale and was "
                       "skipped.")
        elif metric == "price_eur_mwh":
            st.caption(f"Day-ahead prices are published around noon for the next day, so the forecast starts where "
                       f"the published prices end ({fmt_ts(f.ts.min())} UTC). The solver uses published prices as "
                       "they are.")
        else:
            last = actual[actual.metric == metric].ts.max()
            st.caption(f"Carbon intensity arrives with a lag: the last actual is {fmt_ts(last)} UTC. The forecast is "
                       "made from that point; hours before the origin are not stored.")

    st.subheader(f"Regions compared, next {HORIZON_H} hours")
    wide = solver_curves(origin.isoformat(), run)
    if wide.empty:
        st.info("No region has both a price and a carbon forecast for the whole window.")
        return
    cols = [c for c in wide.columns if c.startswith(("price_q", "carbon_q"))]
    comp = wide.groupby("region")[cols].mean().reset_index()
    comp["published_h"] = wide.groupby("region")["price_known"].sum().to_numpy() if "price_known" in wide else 0
    comp["gpus"] = comp.region.map(CAPACITY)
    comp = comp.sort_values("price_q50")
    fig = go.Figure(go.Scatter(
        x=comp.price_q50, y=comp.carbon_q50, mode="markers+text", text=comp.region, textposition="top center",
        marker={"color": ACCENT, "size": 9},
        error_x={"type": "data", "symmetric": False, "array": comp.price_q90 - comp.price_q50,
                 "arrayminus": comp.price_q50 - comp.price_q10, "color": BASE_1, "thickness": 1},
        error_y={"type": "data", "symmetric": False, "array": comp.carbon_q90 - comp.carbon_q50,
                 "arrayminus": comp.carbon_q50 - comp.carbon_q10, "color": BASE_1, "thickness": 1},
        hovertemplate="<b>%{text}</b><br>price %{x:.1f} EUR/MWh<br>carbon %{y:.0f} gCO2eq/kWh<extra></extra>",
    ))
    style(fig, height=420)
    fig.update_xaxes(title_text="Mean price, q50 (EUR/MWh)")
    fig.update_yaxes(title_text="Mean carbon intensity, q50 (gCO2eq/kWh)")
    left, right = st.columns([3, 2])
    with left:
        show(fig)
    with right:
        st.dataframe(
            comp[["region", "price_q50", "price_q10", "price_q90", "carbon_q50", "carbon_q10", "carbon_q90",
                  "published_h", "gpus"]],
            hide_index=True, width="stretch", height=420,
            column_config={
                "region": "Region",
                "price_q50": st.column_config.NumberColumn("Price q50", format="%.1f"),
                "price_q10": st.column_config.NumberColumn("q10", format="%.1f"),
                "price_q90": st.column_config.NumberColumn("q90", format="%.1f"),
                "carbon_q50": st.column_config.NumberColumn("Carbon q50", format="%.0f"),
                "carbon_q10": st.column_config.NumberColumn("q10", format="%.0f"),
                "carbon_q90": st.column_config.NumberColumn("q90", format="%.0f"),
                "published_h": st.column_config.NumberColumn("Hours with published price", format="%d"),
                "gpus": st.column_config.NumberColumn("GPUs (synthetic)", format="%d"),
            },
        )
    st.caption("Bottom left is cheap and clean. These are the curves the solver sees: published day-ahead prices where "
               "they exist, the Timestral forecast elsewhere. Price in EUR/MWh, carbon in gCO2eq/kWh. Whiskers and the "
               "q10 and q90 columns are means of the hourly q10 and q90, which overstate the range of a 72-hour mean. "
               "Regions without a full window of both series are left out.")


# ---------------------------------------------------------------- page 3: evidence

def page_evidence() -> None:
    st.title("Evidence")
    st.info("Honest finding: against the no-forecast baseline, the Timestral forecast adds cost saving, not carbon "
            "saving. Almost all of the emissions saving comes from moving jobs to cleaner grids, which the solver "
            "also does without a forecast.")

    st.header("Forecast backtest")
    scores = backtest_summary()
    if scores.empty:
        st.info("No backtest scores yet. Run `carbonsched backtest`.")
    else:
        win = backtest_window()
        st.markdown(
            f"Rolling origin, one forecast per day at 00:00 UTC: **{win.get('origins', 0)} days** from "
            f"{str(win.get('first_origin', ''))[:10]} to {str(win.get('last_origin', ''))[:10]}, {HORIZON_H} hours "
            f"ahead, **{win.get('series', 0)} series**, {win.get('forecast_points', 0):,} forecast points. Each "
            "forecast saw only data before its origin. Baselines: the same hour on the last day before the "
            "origin (naive 24h) and the same hour a week earlier (naive 168h). Lower MAE is better."
        )
        metrics = [m for m in ("price_eur_mwh", "carbon_g_kwh") if m in set(scores.metric)]
        fig = make_subplots(rows=1, cols=max(len(metrics), 1),
                            subplot_titles=[f"{METRIC_LABEL[m]}: MAE ({METRIC_UNIT[m]})" for m in metrics])
        models = [("mae_timestral", "Timestral", ACCENT, ""), ("mae_naive_24h", "Naive 24h", BASE_1, "/"),
                  ("mae_naive_168h", "Naive 168h", BASE_2, "x")]
        for i, m in enumerate(metrics, start=1):
            part = scores[scores.metric == m]
            for col, label, colour, pattern in models:
                fig.add_trace(go.Bar(
                    x=part.horizon, y=part[col], name=label, legendgroup=label, showlegend=i == 1,
                    marker={"color": colour, "pattern": {"shape": pattern, "fgcolor": INK, "size": 6}},
                    text=[f"{v:.1f}" for v in part[col]], textposition="outside", cliponaxis=False,
                    hovertemplate=f"{label}<br>%{{x}}: MAE %{{y:.2f}} {METRIC_UNIT[m]}<extra></extra>",
                ), row=1, col=i)
            fig.update_xaxes(title_text="Forecast horizon", row=1, col=i)
            fig.update_yaxes(title_text=f"MAE ({METRIC_UNIT[m]})", rangemode="tozero", row=1, col=i)
        style(fig, height=400).update_layout(barmode="group", margin={"t": 50},
                                              legend={"y": -0.25, "yanchor": "top"})
        left, right = st.columns([3, 2])
        with left:
            show(fig)
        cov = go.Figure()
        for m, symbol, dash in (("price_eur_mwh", "circle", "solid"), ("carbon_g_kwh", "square", "dash")):
            part = scores[scores.metric == m]
            if part.empty:
                continue
            cov.add_trace(go.Scatter(
                x=part.horizon, y=part.coverage_80, mode="lines+markers+text", name=METRIC_LABEL[m],
                text=[f"{v:.3f}" for v in part.coverage_80],
                textposition="top center" if m == "carbon_g_kwh" else "bottom center",
                line={"color": ACCENT if m == "price_eur_mwh" else INK, "dash": dash},
                marker={"symbol": symbol, "size": 9},
            ))
        cov.add_hline(y=0.80, line={"color": PUBLISHED, "width": 2, "dash": "dash"}, annotation_text="Target 0.80",
                      annotation_position="top right", annotation_font_color=PUBLISHED)
        style(cov, height=400, title="Coverage of the q10 to q90 band")
        cov.update_layout(legend={"y": -0.25, "yanchor": "top"})
        cov.update_yaxes(title_text="Share of actuals inside the band", range=[0.6, 0.9])
        cov.update_xaxes(title_text="Forecast horizon")
        with right:
            show(cov)
        overall = (scores.coverage_80 * scores.points).sum() / scores.points.sum()
        st.caption(f"Coverage axis starts at 0.6. Over all points the band held {100 * overall:.1f}% of actuals "
                   "against a target of 80%: the intervals are slightly too narrow, so treat q90 as a little "
                   "optimistic. "
                   "Day-ahead prices for tomorrow are published around noon, so the 1-24h price row matters least.")
        st.dataframe(
            scores.assign(metric=scores.metric.map(lambda m: f"{METRIC_LABEL.get(m, m)} ({METRIC_UNIT.get(m, '')})")),
            hide_index=True, width="stretch",
            column_config={
                "metric": "Metric", "horizon": "Horizon", "series": "Series", "points": "Points",
                "mae_timestral": "MAE Timestral", "mae_naive_24h": "MAE naive 24h", "mae_naive_168h": "MAE naive 168h",
                "pct_better_than_naive_24h": st.column_config.NumberColumn("Better than naive 24h (%)", format="%.1f"),
                "pct_better_than_naive_168h": st.column_config.NumberColumn("Better than naive 168h (%)",
                                                                            format="%.1f"),
                "series_beating_both": "Series beating both baselines",
                "coverage_80": st.column_config.NumberColumn("80% interval coverage", format="%.3f"),
            },
        )
        with st.expander("Scores per series (latest scoring)"):
            per = select(
                f"""
                SELECT region, metric, horizon, n AS points, round(mae, 2) AS mae_timestral,
                       round(mae_naive_24h, 2) AS naive_24h, round(mae_naive_168h, 2) AS naive_168h,
                       round(coverage_80, 3) AS coverage
                FROM backtest_scores
                WHERE model = '{safe(settings.timestral_model)}' AND scored_at = (
                    SELECT max(scored_at) FROM backtest_scores WHERE model = '{safe(settings.timestral_model)}')
                ORDER BY coverage
                """,
                ["region", "metric", "horizon", "points", "mae_timestral", "naive_24h", "naive_168h", "coverage"],
            )
            st.dataframe(per, hide_index=True, width="stretch")
            st.caption("Sorted by coverage, worst first. MAE in the unit of the metric (EUR/MWh or gCO2eq/kWh).")

    st.header("Decision replay")
    rep = replay_summary()
    if not rep or not rep.get("origins"):
        st.info("No decision replay yet. Run `carbonsched evaluate`.")
        return
    st.markdown(
        f"The job queue was replayed on **{rep['origins']:.0f} backtest days**. Each schedule was costed with the "
        "prices and carbon intensity that really occurred. All four schedules below are realized figures, not "
        "forecasts."
    )
    saving = {"now": (0.0, 0.0), "static": (rep["static_cost_saving_pct"], rep["static_co2_saving_pct"]),
              "plan": (rep["cost_saving_pct"], rep["co2_saving_pct"]),
              "oracle": (rep["oracle_cost_saving_pct"], rep["oracle_co2_saving_pct"])}
    st.dataframe(
        pd.DataFrame([{
            "Schedule": label, "Cost (EUR)": rep[f"{key}_cost_eur"], "Cost saving (%)": saving[key][0],
            "Emissions (kg CO2eq)": rep[f"{key}_kg"], "Emissions saving (%)": saving[key][1],
        } for key, label, *_ in SCHEDULES]),
        hide_index=True, width="stretch",
        column_config={"Cost (EUR)": st.column_config.NumberColumn(format="localized"),
                       "Emissions (kg CO2eq)": st.column_config.NumberColumn(format="localized"),
                       "Cost saving (%)": st.column_config.NumberColumn(format="%.1f"),
                       "Emissions saving (%)": st.column_config.NumberColumn(format="%.1f")},
    )
    m = st.columns(4)
    m[0].metric("Cost saving the forecast adds", f"{rep['cost_saving_pct'] - rep['static_cost_saving_pct']:.1f} points",
                help="Timestral forecast + solver against the no-forecast solver, both against start-now.")
    m[1].metric("Emissions saving the forecast adds",
                f"{rep['co2_saving_pct'] - rep['static_co2_saving_pct']:+.1f} points",
                help="Close to zero or negative: the carbon gain comes from moving jobs, not from the forecast.")
    m[2].metric("Share of perfect-foresight gain captured", f"{num(rep['pct_of_oracle_gain_captured'], 1)}%",
                help="On cost plus carbon at the internal carbon price. The solver is greedy, so this is the ceiling "
                     "of the policy, not a global optimum.")
    m[3].metric("Days worse than the no-forecast baseline",
                f"{rep['days_worse_than_static']:.0f} of {rep['origins']:.0f}",
                help=f"Days worse than start-now: {rep['days_worse_than_now']:.0f}. Measured on cost plus carbon.")

    daily = select(
        """
        SELECT e.origin_ts AS day, sum(e.plan_cost) AS plan_eur, sum(e.now_cost) AS now_eur,
               sum(e.static_cost) AS static_eur, sum(e.oracle_cost) AS oracle_eur,
               sum(e.plan_kg) AS plan_co2, sum(e.now_kg) AS now_co2,
               sum(e.static_kg) AS static_co2, sum(e.oracle_kg) AS oracle_co2, any(e.eval_id) AS eval
        FROM decision_eval AS e
        WHERE e.eval_id = (SELECT argMax(eval_id, evaluated_at) FROM decision_eval)
        GROUP BY e.origin_ts ORDER BY e.origin_ts
        """,
        ["day", "plan_eur", "now_eur", "static_eur", "oracle_eur", "plan_co2", "now_co2", "static_co2", "oracle_co2",
         "eval"],
    )
    if daily.empty:
        st.info("The decision log has no rows for the latest replay.")
        return
    eval_id = str(daily["eval"].iloc[0])
    view = st.radio("Chart", ["Cumulative", "Per day"], horizontal=True, key="replay_view")
    x = naive(daily.day)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Realized cost (EUR)", "Realized emissions (kg CO2eq)"])
    for i, (suffix, unit) in enumerate((("eur", "EUR"), ("co2", "kg CO2eq")), start=1):
        for key, label, colour, dash, symbol in SCHEDULES:
            y = daily[f"{key}_{suffix}"]
            y = y.cumsum() if view == "Cumulative" else y
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines+markers", name=label, legendgroup=label, showlegend=i == 1,
                line={"color": colour, "dash": dash, "width": 2.5 if key == "plan" else 1.8},
                marker={"symbol": symbol, "size": 5},
                hovertemplate=f"{label}<br>%{{x|%d %b %Y}}: %{{y:,.0f}} {unit}<extra></extra>",
            ), row=1, col=i)
            if view == "Cumulative" and suffix == "eur":
                fig.add_annotation(x=x.iloc[-1], y=float(y.iloc[-1]), text=f" {key}", showarrow=False, xanchor="left",
                                   font={"size": 11, "color": colour}, row=1, col=i)
        fig.update_yaxes(title_text=f"{view} {unit}", rangemode="tozero", row=1, col=i)
        fig.update_xaxes(title_text="Replay day (origin at 00:00 UTC)", row=1, col=i)
    style(fig, height=460).update_layout(margin={"t": 50, "r": 50}, legend={"y": -0.25, "yanchor": "top"})
    show(fig)
    st.caption(f"Replay `{eval_id}`, {len(daily)} days, 12-job synthetic queue. Line labels: now = start now at home; "
               "static = solver on each region's trailing 7-day mean, no forecast; plan = Timestral forecast + solver; "
               "oracle = the same greedy solver given the actuals. Dash and marker differ per schedule. On cost the "
               "plan sits between static and oracle; on emissions plan, static and oracle are nearly the same line.")

    st.subheader("Per job in the replay")
    track = replay_by_job()
    if track.empty:
        st.info("No per-job replay rows.")
        return
    names = job_queue()[["job_id", "name"]]
    st.dataframe(
        track.merge(names, on="job_id", how="left")[["job_id", "name", "origins", "times_shifted", "cost_saving_pct",
                                                      "co2_saving_pct", "times_worse_than_now"]],
        hide_index=True, width="stretch", height=35 * (len(track) + 1) + 3,
        column_config={"job_id": "Job", "name": "Name", "origins": "Days replayed", "times_shifted": "Days shifted",
                       "cost_saving_pct": st.column_config.NumberColumn("Cost saving vs start-now (%)", format="%.1f"),
                       "co2_saving_pct": st.column_config.NumberColumn("Emissions saving vs start-now (%)",
                                                                       format="%.1f"),
                       "times_worse_than_now": "Days worse than start-now"},
    )
    st.caption("Worse than start-now is measured on cost plus carbon at the internal carbon price. Runbook rule 8 "
               "flags a job when that happens on more than a third of the days.")


# ---------------------------------------------------------------- page 4: agent runs

def render_content(content: str, kind: str) -> None:
    text = content or ""
    pretty, is_json = text, False
    if kind in ("tool_call", "tool_result"):
        try:
            pretty, is_json = json.dumps(json.loads(text), indent=2, ensure_ascii=False), True
        except ValueError:
            pass

    def body(value: str) -> None:
        if is_json or kind in ("tool_call", "tool_result"):
            st.code(value, language="json" if is_json else None, wrap_lines=True)
        else:
            st.markdown(md(value))

    if not text.strip():
        st.caption("(no content)")
    elif len(pretty) <= 500:
        body(pretty)
    else:
        st.text(text[:300].replace("\n", " ") + " ...")
        with st.expander(f"Show all {len(text):,} characters"):
            body(pretty)


def page_agents() -> None:
    st.title("Agent runs")
    runs = select(agents.COST_SQL, ["run_id", "started", "tool_calls", "tokens_in", "tokens_out", "llm_seconds"])
    if runs.empty:
        st.info("No agent run recorded yet. Run `carbonsched run` from the command line.")
        return
    extra = select(
        "SELECT run_id, count() AS steps, dateDiff('second', min(ts), max(ts)) AS wall_seconds, "
        "max(trace_id) AS trace FROM agent_outputs GROUP BY run_id",
        ["run_id", "steps", "wall_seconds", "trace"],
    )
    runs = runs.merge(extra, on="run_id", how="left")
    runs["started"] = utc(runs.started).dt.strftime("%Y-%m-%d %H:%M:%S")
    st.dataframe(
        runs[["run_id", "started", "steps", "tool_calls", "tokens_in", "tokens_out", "llm_seconds", "wall_seconds"]],
        hide_index=True, width="stretch",
        column_config={"run_id": "Run", "started": "Started (UTC)", "steps": "Steps", "tool_calls": "Tool calls",
                       "tokens_in": st.column_config.NumberColumn("Tokens in", format="localized"),
                       "tokens_out": st.column_config.NumberColumn("Tokens out", format="localized"),
                       "llm_seconds": st.column_config.NumberColumn("LLM time, summed over steps (s)", format="%.0f"),
                       "wall_seconds": st.column_config.NumberColumn("First to last step (s)", format="%.0f")},
    )
    st.caption("The ten most recent runs. LLM time sums the latency stored on every step; sub-agents' calls are "
               "counted inside the orchestrator's tool calls too, so it can exceed the wall-clock span.")

    run_id = st.selectbox("Run", runs.run_id.tolist(), key="run_pick",
                          format_func=lambda r: f"{r} | started {runs.set_index('run_id').started[r]} UTC")
    steps = select(
        f"SELECT seq, ts, agent, kind, name, content, model, tokens_in, tokens_out, latency_ms, trace_id "
        f"FROM agent_outputs WHERE run_id = '{safe(run_id)}' ORDER BY seq",
        ["seq", "ts", "agent", "kind", "name", "content", "model", "tokens_in", "tokens_out", "latency_ms", "trace_id"],
    )
    if steps.empty:
        st.info("This run has no steps.")
        return
    steps["ts"] = utc(steps.ts)
    trace = next((t for t in steps.trace_id if t), "")
    url = tracing.trace_url(trace) if trace else ""
    left, right = st.columns([3, 2])
    with left:
        per_agent = steps.groupby("agent", sort=False).agg(
            steps=("seq", "count"), tokens_in_sum=("tokens_in", "sum"), tokens_out_sum=("tokens_out", "sum"),
            seconds=("latency_ms", lambda s: s.sum() / 1000)).reset_index()
        st.dataframe(per_agent, hide_index=True, width="stretch",
                     column_config={"agent": "Agent", "steps": "Steps",
                                    "tokens_in_sum": st.column_config.NumberColumn("Tokens in", format="localized"),
                                    "tokens_out_sum": st.column_config.NumberColumn("Tokens out", format="localized"),
                                    "seconds": st.column_config.NumberColumn("Latency, summed (s)", format="%.1f")})
    with right:
        if url:
            st.link_button("Open the Langfuse trace of this run", url)
        elif trace:
            st.caption(f"Langfuse is not configured. Trace id: {trace}")
        who = st.multiselect("Agents (empty shows all)", sorted(steps.agent.unique()), key="f_agent")
        what = st.multiselect("Step kinds (empty shows all)", sorted(steps.kind.unique()), key="f_kind")
    shown = steps
    if who:
        shown = shown[shown.agent.isin(who)]
    if what:
        shown = shown[shown.kind.isin(what)]
    st.subheader(f"Transcript: {len(shown)} of {len(steps)} steps")
    for row in shown.itertuples():
        with st.container(border=True):
            name = f" `{row.name}`" if row.name else ""
            st.markdown(f"**{row.seq}. {row.agent}** | {str(row.kind).replace('_', ' ')}{name}")
            facts = [f"{row.ts:%H:%M:%S} UTC"]
            if row.model:
                facts.append(str(row.model))
            if row.tokens_in or row.tokens_out:
                facts.append(f"{int(row.tokens_in):,} tokens in, {int(row.tokens_out):,} out")
            if row.latency_ms:
                facts.append(f"{row.latency_ms / 1000:.1f} s")
            st.caption(" | ".join(facts))
            render_content(str(row.content), str(row.kind))


# ---------------------------------------------------------------- sidebar and routing

def solve_now() -> None:
    """Same steps as `carbonsched solve`: one Timestral call, the deterministic solver, a pending proposal. No LLM."""
    db = database()
    fc = live_forecast(db)
    origin = pd.Timestamp(fc["origin_ts"])
    queue = jobs.load(db)
    items = scheduler.solve(curves(db, origin, "live", run_id=fc["run_id"]), queue, 100.0, 3.0)
    problems = scheduler.check(items, queue)
    pid = proposals.save(db, items, origin, fc["run_id"], 100.0, "solver")
    st.cache_data.clear()
    st.session_state["pick_next"] = pid
    checks = "all hard checks passed" if not problems else "hard-check problems: " + "; ".join(problems)
    st.session_state["flash"] = f"Solver proposal {pid} saved as pending_approval ({checks})."


def sidebar() -> str:
    with st.sidebar:
        st.markdown("### Carbon- and price-aware job scheduler")
        if "page" not in st.session_state:  # deep link, e.g. ?view=Evidence
            asked = st.query_params.get("view", PAGES[0])
            st.session_state["page"] = asked if asked in PAGES else PAGES[0]
        page = st.radio("View", PAGES, key="page")
        st.divider()
        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption(f"Reads are cached for {TTL} seconds. All times are UTC.")
        with st.expander("Solve now (no LLM)"):
            st.caption("Calls Timestral once for a fresh forecast, runs the deterministic solver and saves a new "
                       "pending proposal written by the solver. No agent and no LLM is involved; nothing is "
                       "dispatched.")
            if st.button("Solve now (no LLM)", width="stretch"):
                try:
                    with st.spinner("Forecasting and solving"):
                        solve_now()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Solve failed: {exc}")
                else:
                    st.rerun()
        st.divider()
        st.caption("Grid data: Energy-Charts (Fraunhofer ISE, CC BY 4.0). Job queue and GPU capacity are synthetic.")
    return page


def main() -> None:
    st.set_page_config(page_title="Carbon-aware job scheduler", layout="wide")
    try:
        database()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not connect to ClickHouse: {exc}")
        st.stop()
    page = sidebar()
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)
    render = {"Proposal": page_proposal, "Forecast": page_forecast, "Evidence": page_evidence,
              "Agent runs": page_agents}[page]
    try:
        render()
    except Exception as exc:  # noqa: BLE001  (a short message, never a traceback; rerun/stop are BaseException)
        st.error(f"This view could not be loaded: {type(exc).__name__}: {exc}")


main()
