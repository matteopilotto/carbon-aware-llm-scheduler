"""Streamlit dashboard: the proposal a human approves, with its uncertainty and the measured evidence beside it.

Run with:  uv run streamlit run src/carbonsched/dashboard.py

Approving or rejecting here writes one row to `approvals`. Nothing is dispatched to a cluster.
"""

from __future__ import annotations

import html
import json
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from carbonsched import agents, backtest, evaluate, jobs, proposals, scheduler, tracing
from carbonsched.config import HORIZON_H, settings
from carbonsched.db import get_db, to_utc
from carbonsched.forecast import curves, live_forecast
from carbonsched.regions import CAPACITY, REGIONS

# One palette for the whole app: the primary green, neutrals, and one accent for warnings and escalations.
PRIMARY = "#1f6f5c"
PRIMARY_DARK = "#134a3d"
INK = "#17212b"
MUTED = "#5b6672"
GRID = "#e3e8eb"
ACCENT = PRIMARY         # Timestral / the plan / the median forecast
BAND = "rgba(31, 111, 92, 0.20)"
SHADE = "rgba(31, 111, 92, 0.13)"
WARN = "#c2410c"         # the one accent: escalations, pending decisions, deadlines, published (not forecast) values
PUBLISHED = WARN
DEADLINE = WARN
BASE_1 = "#9aa5b1"       # naive 24h
BASE_2 = "#cfd8de"       # naive 168h
ORACLE = "#3b4856"
REGION_COLOURS = [PRIMARY, "#b45309", "#1d4ed8", "#a21caf", "#4d7c0f", "#be123c", "#0369a1", "#7c3aed",
                  "#a16207", "#047857", "#9f1239", "#334155", "#c2410c", "#4338ca", "#db2777"]
REGION_COLOUR = {r.code: REGION_COLOURS[i % len(REGION_COLOURS)] for i, r in enumerate(REGIONS)}

METRIC_LABEL = {"price_eur_mwh": "Day-ahead price", "carbon_g_kwh": "Carbon intensity"}
METRIC_UNIT = {"price_eur_mwh": "EUR/MWh", "carbon_g_kwh": "gCO2eq/kWh"}
ACTION_LABEL = {"run_now": "Run now", "defer": "Defer", "move": "Move", "move_and_defer": "Move and defer",
                "unschedulable": "Unschedulable"}
# Replayed schedules: (column prefix, label, colour, dash, marker symbol). Never told apart by colour alone.
SCHEDULES = [
    ("now", "Start now, at home", BASE_1, "dot", "x"),
    ("static", "No forecast: solver on 7-day mean", WARN, "dash", "square"),
    ("plan", "Timestral forecast + solver", ACCENT, "solid", "circle"),
    ("oracle", "Perfect foresight + solver", ORACLE, "dashdot", "diamond"),
]
PAGES = ["Proposal", "Forecast", "Evidence", "Agent runs"]
# Which of the three stages each view belongs to (shown in the page header).
PAGE_STAGES = {"Forecast": (1,), "Evidence": (1, 2), "Agent runs": (2,)}
STAGES = [(1, "Forecast", "Timestral"), (2, "Prescribe", "Mistral agents"), (3, "Approve", "Human")]
THEME = "Forecast, then prescribe"
TTL = 60
FONT = '"Source Sans", "Source Sans Pro", "Source Sans 3", -apple-system, "Segoe UI", sans-serif'

# All custom CSS lives here. No blank lines inside: Markdown would end the HTML block at the first one.
CSS = """
<style>
:root { --p: #1f6f5c; --p-dark: #134a3d; --p-tint: #e8f2ef; --ink: #17212b; --muted: #5b6672; --line: #d5dde2;
  --warn: #c2410c; --warn-tint: #fdeee5; --card: #ffffff; }
.block-container, [data-testid="stMainBlockContainer"] { padding: 3.2rem 2.4rem 4rem; max-width: 1640px; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.ftp-hero { background: linear-gradient(105deg, var(--p-dark) 0%, var(--p) 78%); color: #fff; border-radius: 14px;
  padding: 1.25rem 1.7rem 1.35rem; margin: 0 0 1rem; display: flex; align-items: center; gap: 2rem;
  justify-content: space-between; flex-wrap: wrap; }
.ftp-eyebrow { font-size: 0.86rem; letter-spacing: 0.13em; text-transform: uppercase; font-weight: 700;
  color: rgba(255, 255, 255, 0.82); }
.ftp-title { font-size: 2.55rem; line-height: 1.12; font-weight: 800; letter-spacing: -0.01em; margin: 0.15rem 0; }
.ftp-sub { font-size: 1.12rem; line-height: 1.45; color: rgba(255, 255, 255, 0.93); max-width: 60rem; }
.ftp-steps { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }
.ftp-step { display: flex; align-items: center; gap: 0.5rem; border: 1.5px solid rgba(255, 255, 255, 0.45);
  color: rgba(255, 255, 255, 0.78); border-radius: 999px; padding: 0.3rem 0.95rem 0.3rem 0.35rem; font-weight: 600;
  font-size: 1rem; white-space: nowrap; }
.ftp-step b { display: inline-flex; width: 1.6rem; height: 1.6rem; border-radius: 50%; align-items: center;
  justify-content: center; border: 1.5px solid rgba(255, 255, 255, 0.6); font-size: 0.95rem; }
.ftp-step small { font-size: 0.82rem; font-weight: 400; opacity: 0.9; }
.ftp-step.on { background: #fff; color: var(--p-dark); border-color: #fff; }
.ftp-step.on b { background: var(--p-dark); color: #fff; border-color: var(--p-dark); }
.ftp-sep { color: rgba(255, 255, 255, 0.7); font-weight: 700; }
.ftp-stages { display: grid; grid-template-columns: 1fr 2.2rem 1fr 2.2rem 1fr; align-items: stretch;
  margin: 0.4rem 0 0.3rem; }
.ftp-stage { background: var(--card); border: 1px solid var(--line); border-top: 6px solid var(--p);
  border-radius: 12px; padding: 0.95rem 1.15rem 1rem; box-shadow: 0 1px 3px rgba(23, 33, 43, 0.07); }
.ftp-stage.first { background: var(--p-tint); border-color: var(--p); border-width: 2px; border-top-width: 6px; }
.ftp-stage-head { display: flex; align-items: center; gap: 0.6rem; }
.ftp-num { display: inline-flex; flex: none; width: 2.1rem; height: 2.1rem; border-radius: 50%; background: var(--p);
  color: #fff; font-weight: 800; font-size: 1.2rem; align-items: center; justify-content: center; }
.ftp-stage-name { font-size: 1.25rem; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--p-dark); }
.ftp-actor { margin-left: auto; font-size: 0.86rem; font-weight: 700; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--muted); text-align: right; white-space: nowrap; }
.ftp-stage-big { font-size: 1.6rem; font-weight: 800; line-height: 1.25; margin: 0.5rem 0 0.3rem; color: var(--ink); }
.ftp-stage-big code { font-size: 0.62em !important; font-weight: 600; white-space: nowrap; vertical-align: middle; }
.ftp-stage-big code, .ftp-facts code, .ftp-tag code, .ftp-stack code { font-size: 0.86em;
  background: rgba(31, 111, 92, 0.10); color: var(--p-dark); padding: 0.08em 0.4em; border-radius: 5px; }
.ftp-stage-note { color: var(--muted); font-size: 0.98rem; margin-bottom: 0.45rem; }
.ftp-facts { display: grid; grid-template-columns: max-content 1fr; gap: 0.3rem 0.8rem; font-size: 1rem;
  line-height: 1.35; margin-top: 0.45rem; align-items: baseline; }
.ftp-facts .k { color: var(--muted); }
.ftp-facts .v { color: var(--ink); font-weight: 600; }
.ftp-arrow { display: flex; align-items: center; justify-content: center; }
.ftp-arrow::before { content: ""; width: 0; height: 0; border-top: 0.75rem solid transparent;
  border-bottom: 0.75rem solid transparent; border-left: 1rem solid var(--p); }
.ftp-chain { display: flex; align-items: center; flex-wrap: wrap; gap: 0.2rem; }
.ftp-chain span { border: 1px solid var(--line); background: #f4f7f8; border-radius: 6px; padding: 0.02rem 0.45rem;
  font-weight: 600; font-size: 0.9rem; white-space: nowrap; }
.ftp-chain i { font-style: normal; color: var(--muted); }
.ftp-pill { display: inline-block; border-radius: 999px; padding: 0.1rem 0.75rem; font-weight: 700;
  font-size: 0.95rem; border: 1.5px solid var(--muted); color: var(--muted); background: #fff; white-space: nowrap;
  vertical-align: baseline; }
.ftp-pill.ok { border-color: var(--p); color: var(--p-dark); background: var(--p-tint); }
.ftp-pill.wait { border-color: var(--warn); color: var(--warn); background: var(--warn-tint); border-style: dashed; }
.ftp-pill.alert { border-color: var(--warn); color: #fff; background: var(--warn); text-transform: uppercase;
  letter-spacing: 0.07em; padding: 0.14rem 0.9rem; box-shadow: 0 0 0 3px var(--warn-tint); }
.ftp-pill.no { border-color: var(--ink); color: #fff; background: var(--ink); }
.ftp-meta { color: var(--muted); font-size: 1rem; margin: 0.15rem 0 0.2rem; }
.ftp-meta b { color: var(--ink); }
.ftp-tiles { display: grid; gap: 0.9rem; margin: 0.5rem 0 0.6rem; }
.ftp-kpi { background: var(--card); border: 1px solid var(--line); border-left: 6px solid var(--p);
  border-radius: 12px; padding: 0.8rem 1.1rem 0.85rem; box-shadow: 0 1px 3px rgba(23, 33, 43, 0.07); }
.ftp-kpi.warn { border-left-color: var(--warn); }
.ftp-kpi-label { font-size: 0.86rem; letter-spacing: 0.09em; text-transform: uppercase; font-weight: 700;
  color: var(--muted); }
.ftp-kpi-row { display: flex; align-items: baseline; flex-wrap: wrap; gap: 0.1rem 0.8rem; margin: 0.1rem 0 0.15rem; }
.ftp-kpi-value { font-size: 2.2rem; font-weight: 800; line-height: 1.15; color: var(--ink);
  font-variant-numeric: tabular-nums; }
.ftp-kpi-value small { font-size: 0.5em; font-weight: 700; color: var(--muted); }
.ftp-kpi-side { font-size: 1.15rem; font-weight: 700; color: var(--muted); font-variant-numeric: tabular-nums; }
.ftp-kpi-sub { font-size: 1rem; line-height: 1.4; color: var(--ink); }
.ftp-kpi-sub b { color: var(--p-dark); }
.ftp-kpi-foot { font-size: 0.88rem; color: var(--muted); margin-top: 0.3rem; }
.ftp-section { display: flex; align-items: center; gap: 0.7rem; flex-wrap: wrap; border-top: 2px solid var(--line);
  margin: 1.7rem 0 0.5rem; padding-top: 1rem; }
.ftp-section-title { font-size: 1.6rem; font-weight: 800; color: var(--ink); line-height: 1.2; }
.ftp-section-stage { font-size: 0.86rem; letter-spacing: 0.1em; text-transform: uppercase; font-weight: 800;
  color: var(--p-dark); background: var(--p-tint); border-radius: 6px; padding: 0.12rem 0.55rem; }
.ftp-section-sub { flex-basis: 100%; color: var(--muted); font-size: 1.02rem; line-height: 1.45; margin-top: -0.2rem; }
.ftp-tag { display: inline-block; background: var(--p-tint); border: 1px solid var(--p); border-radius: 8px;
  padding: 0.3rem 0.8rem; font-size: 1rem; line-height: 1.5; color: var(--ink); margin: 0.15rem 0 0.4rem; }
.ftp-tag i { font-style: normal; color: var(--muted); padding: 0 0.45rem; }
.ftp-tag b { color: var(--p-dark); letter-spacing: 0.02em; }
.ftp-note { border-left: 6px solid var(--p); background: #f4f7f8; border-radius: 0 10px 10px 0;
  padding: 0.7rem 1.1rem; font-size: 1.05rem; line-height: 1.5; margin: 0.4rem 0 0.7rem; color: var(--ink); }
.ftp-note.warn { border-left-color: var(--warn); background: var(--warn-tint); }
.ftp-note b.lead { text-transform: uppercase; letter-spacing: 0.07em; font-size: 0.88rem; color: var(--p-dark);
  margin-right: 0.4rem; }
.ftp-note.warn b.lead { color: var(--warn); }
.ftp-card-title { font-size: 0.86rem; letter-spacing: 0.1em; text-transform: uppercase; font-weight: 800;
  color: var(--p-dark); margin-bottom: 0.2rem; }
.ftp-brand { font-size: 1.3rem; font-weight: 800; line-height: 1.2; color: var(--p-dark); }
.ftp-brand-sub { color: var(--muted); font-size: 0.95rem; margin: 0.15rem 0 0.4rem; }
.ftp-stack { display: grid; grid-template-columns: max-content 1fr; gap: 0.3rem 0.6rem; font-size: 0.95rem;
  line-height: 1.35; margin: 0.2rem 0; align-items: baseline; }
.ftp-stack .n { font-weight: 800; color: var(--p-dark); }
.ftp-stack .r { color: var(--ink); }
.ftp-stack .r small { display: block; color: var(--muted); font-size: 0.86rem; }
.st-key-doc { background: #fffefb; border: 1px solid var(--line); border-radius: 12px;
  padding: 1.3rem 1.7rem 1.1rem; box-shadow: 0 1px 3px rgba(23, 33, 43, 0.07); }
.st-key-doc [data-testid="stMarkdownContainer"] { max-width: 46rem; font-size: 1.06rem; line-height: 1.6; }
.st-key-doc [data-testid="stMarkdownContainer"] li { margin: 0.2rem 0; }
.st-key-doc [data-testid="stMarkdownContainer"] p:first-child { font-size: 1.16rem; font-weight: 600; }
.st-key-doc .ftp-card-title { border-bottom: 1px solid var(--line); padding-bottom: 0.5rem; margin-bottom: 0.4rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: 0.93rem;
  color: var(--muted) !important; opacity: 1; }
div[data-testid="stForm"] button, [data-testid="stLinkButton"] a { font-weight: 700; }
</style>
"""


# ---------------------------------------------------------------- page furniture (all HTML goes through here)

def esc(value) -> str:
    return html.escape(str(value), quote=True)


def raw(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


PILL_KIND = {"approved": "ok", "approve": "ok", "pending_approval": "wait", "revise": "wait", "escalate": "alert",
             "rejected": "no"}


def pill(label: str, kind: str = "") -> str:
    """Status or verdict as a pill. The word carries the meaning; fill and border only reinforce it."""
    return f'<span class="ftp-pill {PILL_KIND.get(kind, "")}">{esc(label)}</span>'


def hero(page: str) -> None:
    if page == "Proposal":
        raw('<div class="ftp-hero"><div>'
            '<div class="ftp-eyebrow">Carbon- and price-aware GPU job scheduler</div>'
            f'<div class="ftp-title">{THEME}</div>'
            f'<div class="ftp-sub">Timestral forecasts electricity price and carbon intensity {HORIZON_H} hours ahead '
            f'for {len(REGIONS)} European grids. Mistral agents turn that forecast into a schedule. A human approves; '
            'nothing is dispatched.</div></div></div>')
        return
    on = PAGE_STAGES.get(page, ())
    steps = '<span class="ftp-sep">&gt;</span>'.join(
        f'<span class="ftp-step{" on" if n in on else ""}"><b>{n}</b>{name} <small>{actor}</small></span>'
        for n, name, actor in STAGES)
    sub = {"Forecast": "Stage 1. What Timestral expects for the next hours, per region, with its q10 to q90 band.",
           "Evidence": "Was the forecast right, and did deciding on it pay off? Measured on past days.",
           "Agent runs": "Stage 2. Every message, tool call and tool result of the Mistral agents, as stored."}[page]
    raw(f'<div class="ftp-hero"><div><div class="ftp-eyebrow">{THEME}</div><div class="ftp-title">{esc(page)}</div>'
        f'<div class="ftp-sub">{sub}</div></div><div class="ftp-steps">{steps}</div></div>')


def section(title: str, sub: str = "", stage: str = "") -> None:
    tag = f'<span class="ftp-section-stage">{esc(stage)}</span>' if stage else ""
    note = f'<div class="ftp-section-sub">{sub}</div>' if sub else ""
    raw(f'<div class="ftp-section">{tag}<span class="ftp-section-title">{esc(title)}</span>{note}</div>')


def card_title(text: str) -> None:
    raw(f'<div class="ftp-card-title">{esc(text)}</div>')


def note(lead: str, body: str, warn: bool = False) -> None:
    """A callout. `body` is trusted HTML written in this file."""
    raw(f'<div class="ftp-note{" warn" if warn else ""}"><b class="lead">{esc(lead)}</b>{body}</div>')


def tile(label: str, value: str, side: str = "", sub: str = "", foot: str = "", warn: bool = False) -> str:
    """One KPI tile. `value`, `side`, `sub` are trusted HTML written in this file."""
    side = f'<span class="ftp-kpi-side">{side}</span>' if side else ""
    sub = f'<div class="ftp-kpi-sub">{sub}</div>' if sub else ""
    foot = f'<div class="ftp-kpi-foot">{foot}</div>' if foot else ""
    return (f'<div class="ftp-kpi{" warn" if warn else ""}"><div class="ftp-kpi-label">{esc(label)}</div>'
            f'<div class="ftp-kpi-row"><span class="ftp-kpi-value">{value}</span>{side}</div>{sub}{foot}</div>')


def tiles(cells: list[str]) -> None:
    raw(f'<div class="ftp-tiles" style="grid-template-columns: repeat({len(cells)}, minmax(0, 1fr));">'
        + "".join(cells) + "</div>")


def timestral_tag(model: str, made, run: str = "", extra: str = "") -> None:
    """The label that sits beside every forecast number or chart."""
    parts = [f"<b>Timestral forecast</b> <code>{esc(model)}</code>"]
    if made is not None and not pd.isna(made):
        parts.append(f"made {fmt_ts(made)} UTC")
    if run:
        parts.append(f"run <code>{esc(run)}</code>")
    if extra:
        parts.append(extra)
    raw('<div class="ftp-tag">' + "<i>|</i>".join(parts) + "</div>")


def model_name(model: str) -> str:
    return "Mistral Large 4" if str(model).startswith("mistral-large-4") else str(model)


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
    """One look for every chart: same font, grid, legend position and hover."""
    fig.update_layout(
        template="plotly_white", height=height, font={"color": INK, "size": 15, "family": FONT},
        title={"text": title, "font": {"size": 18, "color": INK}, "x": 0, "xanchor": "left"} if title else None,
        margin={"l": 10, "r": 16, "t": 56 if title else 24, "b": 10}, paper_bgcolor="white", plot_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "font": {"size": 14}},
        hoverlabel={"namelength": -1, "font": {"size": 14, "family": FONT}},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=BASE_1, ticks="outside", tickcolor=BASE_1,
                     title_font={"size": 15}, tickfont={"size": 14})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font={"size": 15}, tickfont={"size": 14})
    fig.update_annotations(font_size=16)
    return fig


def mark_time(fig: go.Figure, ts: pd.Timestamp, label: str, row: int | None = None, col: int | None = None,
              colour: str = INK, dash: str = "dot", width: float = 1.5, anchor: str = "left") -> None:
    """Vertical marker at a timestamp, labelled in words. With row and col it stays inside one subplot."""
    x = to_utc(ts).tz_localize(None)
    where = {"row": row, "col": col, "yref": "y domain"} if row else {"yref": "paper"}
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, line={"color": colour, "width": width, "dash": dash}, **where)
    if label:
        fig.add_annotation(x=x, y=1, text=label, showarrow=False, xanchor=anchor, yanchor="bottom",
                           font={"size": 13, "color": colour}, **where)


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


FORECAST_COLUMNS = ["region", "metric", "ts", "q10", "q50", "q90", "model_name", "made", "run"]


def run_forecast(run_id: str, origin: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    """The Timestral rows behind one proposal, and where they came from.

    `forecasts` is a ReplacingMergeTree keyed without run_id: a later live run for the same origin replaces an
    earlier one, at once under FINAL and for good after a merge. Source is "own" (the proposal's run, FINAL),
    "unmerged" (its own rows, superseded but still on disk), "later" (the run that replaced it) or "none".
    """
    base = ("SELECT region, metric, ts, q10, q50, q90, model AS model_name, made_at AS made, run_id AS run "
            "FROM forecasts {final} WHERE {where}")
    mine = f"run_id = '{safe(run_id)}'"
    fc, source = select(base.format(final="FINAL", where=mine), FORECAST_COLUMNS), "own"
    if fc.empty and run_id:
        fc, source = select(base.format(final="", where=mine) + " ORDER BY made_at DESC LIMIT 1 BY region, metric, ts",
                            FORECAST_COLUMNS), "unmerged"
    if fc.empty:
        fc, source = select(base.format(final="FINAL", where=f"kind = 'live' AND origin_ts = {sql_ts(origin)}"),
                            FORECAST_COLUMNS), "later"
    if fc.empty:
        return fc, "none"
    fc = fc.copy()
    fc["ts"] = utc(fc.ts)
    return fc, source


def forecast_log(run_id: str) -> dict:
    """What the agent run logged when it called Timestral: the forecast tool result naming this run id."""
    if not run_id:
        return {}
    df = select(
        "SELECT ts AS logged, content AS body FROM agent_outputs WHERE kind = 'tool_result' "
        f"AND position(content, '{safe(run_id)}') > 0 AND position(content, 'timestral_latency_ms') > 0 "
        "ORDER BY ts LIMIT 1",
        ["logged", "body"],
    )
    if df.empty:
        return {}
    body, out = str(df.body.iloc[0]), {"made": df.logged.iloc[0]}
    for key, pattern in (("series", r'"series": (\d+)'), ("rows", r'"rows": (\d+)'), ("model", r'"model": "([^"]+)"')):
        hit = re.search(pattern, body)
        if hit:
            out[key] = hit.group(1)
    return out


def judge_scores(pid: str) -> pd.DataFrame:
    return select(
        f"""
        SELECT criterion, score, rationale, judge_model, judged_at, trace_id FROM judge_scores
        WHERE proposal_id = '{safe(pid)}' ORDER BY judged_at DESC LIMIT 1 BY criterion
        """,
        ["criterion", "score", "rationale", "judge_model", "judged_at", "trace_id"],
    )


def backtest_headline() -> dict:
    """Points-weighted backtest figures per metric: error against naive 24h, and 80% interval coverage."""
    scores = backtest_summary()
    if scores.empty:
        return {}
    out: dict = {"coverage": 100 * (scores.coverage_80 * scores.points).sum() / scores.points.sum()}
    for metric, key in (("price_eur_mwh", "price"), ("carbon_g_kwh", "carbon")):
        part = scores[scores.metric == metric]
        naive_mae = (part.mae_naive_24h * part.points).sum()
        if len(part) and naive_mae > 0:
            out[key] = 100 * (1 - (part.mae_timestral * part.points).sum() / naive_mae)
    return out


def facts(rows: list[tuple[str, str]]) -> str:
    return '<div class="ftp-facts">' + "".join(
        f'<span class="k">{esc(k)}</span><span class="v">{v}</span>' for k, v in rows) + "</div>"


def stage_cards(head: pd.Series, origin: pd.Timestamp, fc: pd.DataFrame, source: str, items: pd.DataFrame,
                judged: pd.DataFrame, status: str, last: pd.Series | None) -> None:
    """The three stages with the real values of the selected proposal."""
    run = str(head.forecast_run or "")
    # 1 FORECAST
    log = {} if source in ("own", "unmerged") else forecast_log(run)
    if source in ("own", "unmerged"):
        model = str(fc.model_name.iloc[0])
        size = f"{fc.groupby(['region', 'metric']).ngroups} series, {len(fc):,} points"
        made = f"{fmt_ts(utc(fc.made).max())} UTC"
    elif log:
        model = log.get("model", settings.timestral_model)
        size = f"{log.get('series', 'n/a')} series, {int(log.get('rows', 0)):,} points"
        made = f"{fmt_ts(log['made'])} UTC"
    else:
        model, size, made = settings.timestral_model, "not stored", "not stored"
    if source in ("later", "none"):
        size += " (rows since replaced)"
    bt = backtest_headline()
    win = backtest_window() if bt else {}
    if bt:
        better = " and ".join(f"{bt[k]:.0f}% ({k})" for k in ("price", "carbon") if k in bt)
        tested = (f"error {better} below naive 24h; {bt['coverage']:.0f}% of actuals in the 80% band "
                  f"({win.get('origins', 0)} days)")
    else:
        tested = "no backtest stored"
    one = (
        '<div class="ftp-stage first"><div class="ftp-stage-head"><span class="ftp-num">1</span>'
        '<span class="ftp-stage-name">Forecast</span><span class="ftp-actor">Timestral</span></div>'
        f'<div class="ftp-stage-big">Timestral <code>{esc(model)}</code></div>'
        + facts([("Forecast run", f"<code>{esc(run or 'none')}</code>"),
                 ("Origin", f"{fmt_ts(origin)} UTC"), ("Made at", made), ("Size", size),
                 ("Horizon", f"{HORIZON_H} h, hourly, q10 / q50 / q90"), ("Backtest", tested)])
        + "</div>")
    # 2 PRESCRIBE
    shifted = int((~items.action.isin(["run_now", "unschedulable"])).sum()) if len(items) else 0
    by_agents = str(head.author) == "agents"
    overall = judged[judged.criterion == "overall"]
    judge = f"{float(overall.score.iloc[0]):.1f} / 5 overall" if len(overall) else "not judged"
    steps = ["solver", "critic", "drafter", "judge"] if by_agents else ["solver"]
    chain = '<span class="ftp-chain">' + "<i>&gt;</i>".join(f"<span>{s}</span>" for s in steps) + "</span>"
    if by_agents:
        big = f"{esc(model_name(settings.orchestrator_model))} <code>{esc(settings.orchestrator_model)}</code>"
        told = "Orchestrator. Its solver tool reads the Timestral forecast."
    else:
        big, told = "Deterministic solver", "No Mistral agent ran for this proposal: forecast, then solver only."
    verdict = pill(head.verdict, head.verdict) if head.verdict else pill("none: no critic ran")
    two = (
        '<div class="ftp-stage"><div class="ftp-stage-head"><span class="ftp-num">2</span>'
        '<span class="ftp-stage-name">Prescribe</span><span class="ftp-actor">Mistral agents</span></div>'
        f'<div class="ftp-stage-big">{big}</div><div class="ftp-stage-note">{told}</div>'
        + facts([("Chain", chain), ("Critic verdict", verdict), ("Judge score", judge),
                 ("Jobs shifted", f"{shifted} of {len(items)} against starting now")])
        + "</div>")
    # 3 APPROVE
    if last is not None:
        who, when = esc(last.who), f"{fmt_ts(last.at_ts)} UTC"
    else:
        who, when = "nobody yet", "waiting for a human"
    dispatch = "nothing; a decision is one row in ClickHouse table <code>approvals</code>"
    three = (
        '<div class="ftp-stage"><div class="ftp-stage-head"><span class="ftp-num">3</span>'
        '<span class="ftp-stage-name">Approve</span><span class="ftp-actor">Human</span></div>'
        f'<div class="ftp-stage-big">{pill(status, status)}</div>'
        '<div class="ftp-stage-note">A named person decides. Agents only propose.</div>'
        + facts([("Decided by", who), ("Decided at", when), ("Dispatch", dispatch)])
        + "</div>")
    arrow = '<div class="ftp-arrow"></div>'
    raw(f'<div class="ftp-stages">{one}{arrow}{two}{arrow}{three}</div>')


def kpi_tiles(totals: dict, items: pd.DataFrame) -> None:
    def money(key_q50: str, key_q90: str, key_base: str, key_saving: str, label: str, unit: str) -> str:
        q50, q90, base = totals.get(key_q50), totals.get(key_q90), totals.get(key_base)
        if q50 is None or q90 is None:
            return tile(label, "n/a", sub="No totals stored for this proposal.")
        pre, post = ("EUR ", "") if unit == "EUR" else ("", f" {unit}")
        value = f"<small>{pre}</small>{num(q50)}<small>{post}</small>"
        sub = f"Starting now at home: {pre}{num(base)}{post}."
        if base:
            saving = totals.get(key_saving)
            s50 = saving if saving is not None else 100 * (1 - q50 / base)
            sub = (f"<b>{num(s50, 1)}% lower</b> than starting now at home ({pre}{num(base)}{post}); "
                   f"{num(100 * (1 - q90 / base), 1)}% lower if q90 happens.")
        return tile(label, value, side=f"q90 {num(q90)}", sub=sub,
                    foot="Timestral forecast: q50 is the median, q90 the pessimistic case")

    cells = [
        money("cost_eur_q50", "cost_eur_q90", "run_now_cost_eur_q50", "cost_saving_pct_q50", "Electricity cost, q50",
              "EUR"),
        money("kg_co2_q50", "kg_co2_q90", "run_now_kg_co2_q50", "co2_saving_pct_q50", "Emissions, q50", "kg CO2eq"),
    ]
    actions = totals.get("by_action") or {}
    shifted = int((~items.action.isin(["run_now", "unschedulable"])).sum()) if len(items) else 0
    stuck = int(totals.get("unschedulable", 0) or 0)
    cells.append(tile(
        "Jobs shifted", f"{shifted} <small>of {totals.get('jobs', len(items))}</small>",
        side=f"{stuck} unschedulable", warn=stuck > 0,
        sub=", ".join(f"{ACTION_LABEL.get(k, k)}: {v}" for k, v in actions.items()) or "No breakdown stored.",
        foot="Shifted means moved to another region, deferred, or both"))
    tiles(cells)


def behind_chart(job: pd.Series, origin: pd.Timestamp, fc: pd.DataFrame, actual: pd.DataFrame,
                 model: str) -> tuple[go.Figure, list[dict]]:
    """Timestral forecast for the job's chosen region and, if different, its home region.

    Published values at or after the origin replace the forecast, exactly as `forecast.curves` does for the solver.
    """
    chosen, home = str(job.region), str(job.home_region or job.region)
    regions = [chosen] if chosen == home else [chosen, home]
    titles = [f"<b>{chosen}</b>: chosen region" + (" (also home)" if chosen == home else "")]
    if chosen != home:
        titles.append(f"<b>{home}</b>: home region, the start-now baseline")
    metrics = ("price_eur_mwh", "carbon_g_kwh")
    fig = make_subplots(rows=2, cols=len(regions), shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.07,
                        horizontal_spacing=0.035, column_titles=titles)
    style(fig, height=620)
    fig.update_annotations(yshift=26, font_size=17)  # column titles sit above the origin and deadline labels
    hours = [to_utc(h) for h in list(job.hours)] if job.action != "unschedulable" else []
    now_hours = [origin + pd.Timedelta(hours=i) for i in range(int(job.duration_h or len(hours) or 0))]
    end = origin + pd.Timedelta(hours=HORIZON_H)
    means: list[dict] = []
    legend_done: set[str] = set()
    span = {m: [0.0, 1.0] for m in metrics}  # y range per row, set by hand so both columns share one scale

    def trace(name: str, row: int, col: int, **kw) -> None:
        fig.add_trace(go.Scatter(name=name, legendgroup=name, showlegend=name not in legend_done, **kw),
                      row=row, col=col)
        legend_done.add(name)

    for col, region in enumerate(regions, start=1):
        for row, metric in enumerate(metrics, start=1):
            unit = METRIC_UNIT[metric]
            a = actual[(actual.region == region) & (actual.metric == metric)].sort_values("ts")
            before, known = a[a.ts < origin], a[(a.ts >= origin) & (a.ts < end)]
            f = fc[(fc.region == region) & (fc.metric == metric)].sort_values("ts")
            f = f[~f.ts.isin(known.ts)]
            drawn = pd.concat([before.value, known.value, f.q10, f.q90]).dropna()
            if len(drawn):
                span[metric] = [min(span[metric][0], float(drawn.min())), max(span[metric][1], float(drawn.max()))]
            if not before.empty:
                trace("Actual before the forecast origin", row, col, x=naive(before.ts), y=before.value,
                      mode="lines", line={"color": BASE_1, "width": 1.5},
                      hovertemplate="%{x|%a %d %b %H:%M} UTC<br>actual %{y:.1f} " + unit + "<extra></extra>")
            if not known.empty:
                label = ("Published day-ahead price (known, not forecast; the solver uses it as is)"
                         if metric == "price_eur_mwh" else "Actual at or after the origin (replaces the forecast)")
                trace(label, row, col, x=naive(known.ts), y=known.value, mode="lines+markers",
                      line={"color": PUBLISHED, "width": 2, "shape": "hv"}, marker={"size": 5, "symbol": "square"},
                      hovertemplate="%{x|%a %d %b %H:%M} UTC<br>published %{y:.1f} " + unit + "<extra></extra>")
            if not f.empty:
                x = naive(f.ts)
                fig.add_trace(go.Scatter(x=x, y=f.q10, mode="lines", line={"width": 0}, showlegend=False,
                                         hoverinfo="skip"), row=row, col=col)
                trace(f"Timestral {model} q10 to q90 (80% interval)", row, col, x=x, y=f.q90, mode="lines",
                      line={"width": 0}, fill="tonexty", fillcolor=BAND, customdata=f.q10,
                      hovertemplate="q10 %{customdata:.1f}, q90 %{y:.1f} " + unit + "<extra></extra>")
                trace(f"Timestral {model} q50 (median)", row, col, x=x, y=f.q50, mode="lines",
                      line={"color": ACCENT, "width": 3},
                      hovertemplate="%{x|%a %d %b %H:%M} UTC<br>Timestral q50 %{y:.1f} " + unit + "<extra></extra>")
                if col == len(regions):  # direct label at the end of the line, so the legend is not needed
                    fig.add_annotation(x=x.iloc[-1], y=float(f.q50.iloc[-1]), text=" Timestral<br> q50",
                                       showarrow=False, xanchor="left", align="left",
                                       font={"size": 13, "color": PRIMARY_DARK}, row=row, col=col)
            # What the solver saw: published where it exists, Timestral q50 elsewhere.
            seen = pd.concat([known.set_index("ts").value, f.set_index("ts").q50]).sort_index()
            window = hours if region == chosen else []
            base = now_hours if region == home else []
            for kind, wanted in (("scheduled", window), ("start-now", base)):
                got = seen.reindex(wanted).dropna() if wanted else pd.Series(dtype=float)
                if len(got):
                    means.append({"region": region, "metric": metric, "window": kind, "mean": float(got.mean()),
                                  "hours": len(wanted), "covered": len(got)})
            fig.update_yaxes(title_text=f"{METRIC_LABEL[metric]} ({unit})" if col == 1 else None, row=row, col=col)
            # Start-now window at home: outlined, hatched by a dotted border, so it never relies on colour.
            if region == home and now_hours and job.action != "run_now":
                x0, x1 = to_utc(now_hours[0]).tz_localize(None), to_utc(now_hours[-1]).tz_localize(None)
                fig.add_shape(type="rect", x0=x0, x1=x1 + pd.Timedelta(hours=1), y0=0, y1=1, yref="y domain",
                              fillcolor="rgba(91, 102, 114, 0.10)", line={"color": MUTED, "width": 1.5, "dash": "dot"},
                              layer="below", row=row, col=col)
                if row == 1:
                    fig.add_annotation(x=x0, y=0.02, yref="y domain", text=" if started now", showarrow=False,
                                       xanchor="left", yanchor="bottom", font={"size": 13, "color": MUTED},
                                       row=row, col=col)
            if region == chosen:
                for i, (s0, s1) in enumerate(segments(hours)):
                    fig.add_shape(type="rect", x0=s0, x1=s1, y0=0, y1=1, yref="y domain", fillcolor=SHADE,
                                  line={"color": ACCENT, "width": 2}, layer="below", row=row, col=col)
                    if row == 1 and i == 0:
                        fig.add_annotation(x=s0, y=0.98, yref="y domain", text="<b>scheduled</b> ", showarrow=False,
                                           xanchor="right", yanchor="top", font={"size": 14, "color": PRIMARY_DARK},
                                           row=row, col=col)
            mark_time(fig, origin, "origin" if row == 1 else "", row=row, col=col, colour=MUTED, anchor="right")
            if not pd.isna(job.deadline):
                mark_time(fig, job.deadline, "<b>Deadline</b>" if row == 1 else "", row=row, col=col,
                          colour=DEADLINE, dash="dash", width=2.5)
            if row == 2:
                fig.update_xaxes(title_text="Time (UTC)", row=row, col=col)
    start = to_utc(origin).tz_localize(None)
    fig.update_xaxes(type="date", tickformat="%a %d %b<br>%H:%M", dtick=24 * 3600 * 1000,
                     tick0=start.normalize(), minor={"dtick": 6 * 3600 * 1000, "ticks": "outside", "showgrid": False},
                     range=[start - pd.Timedelta(hours=12), start + pd.Timedelta(hours=HORIZON_H + 1)])
    for row, metric in enumerate(metrics, start=1):
        low, high = span[metric]
        pad = 0.08 * (high - low)
        fig.update_yaxes(range=[low - pad if low < 0 else 0, high + pad], row=row)
    fig.update_layout(hovermode="x unified", legend={"y": -0.2, "yanchor": "top"},
                      margin={"t": 84, "r": 76})
    return fig, means


def behind_section(items: pd.DataFrame, origin: pd.Timestamp, fc: pd.DataFrame, source: str, run: str) -> None:
    """Stage 1 feeding stage 2: the Timestral curves the solver read when it placed one job."""
    section("Forecast behind this decision", stage="1 Forecast > 2 Prescribe",
            sub="Pick a job to see the Timestral forecast the solver read when it chose where and when to run it.")
    if fc.empty:
        note("No forecast rows", f"Forecast run <code>{esc(run or 'none')}</code> is not stored in table "
             "<code>forecasts</code> any more, so its curves cannot be drawn. The schedule below was still computed "
             "from it.", warn=True)
        return
    model, shown = str(fc.model_name.iloc[0]), str(fc.run.iloc[0])
    if source == "later":
        note("Later run shown",
             f"this proposal was computed from Timestral run <code>{esc(run)}</code>. Table <code>forecasts</code> "
             "keeps one row per model, region, metric, origin and hour, so a later Timestral run for the same origin, "
             f"<code>{esc(shown)}</code>, has replaced its rows. The curves below are that later run: same model, "
             "same origin. Values can differ slightly from the ones the solver read.", warn=True)
    extra = {"own": "the run this proposal was computed from",
             "unmerged": "the run this proposal was computed from (superseded since; original rows)",
             "later": "stand-in for the proposal's own run, see above"}[source]
    timestral_tag(model, utc(fc.made).max(), shown, extra)
    rows = items.set_index("job_id")
    moved = items[items.region != items.home_region].sort_values(["priority", "job_id"])
    default = moved.job_id.iloc[0] if len(moved) else items.job_id.iloc[0]
    ids = items.job_id.tolist()

    def option(j: str) -> str:
        r = rows.loc[j]
        route = f"{r.home_region} to {r.region}" if r.home_region != r.region else f"stays in {r.region}"
        prio = "" if pd.isna(r.priority) else f" | priority {int(r.priority)}"
        return f"{j} {r['name']} | {ACTION_LABEL.get(r.action, r.action)} | {route}{prio}"

    job_id = st.selectbox("Job", ids, index=ids.index(default), format_func=option,
                          key=f"fjob-{rows.proposal_id.iloc[0]}")
    job = rows.loc[job_id]
    regions = sorted({str(job.region), str(job.home_region or job.region)})
    listed = ", ".join(f"'{safe(r)}'" for r in regions)
    first, end = origin - pd.Timedelta(hours=24), origin + pd.Timedelta(hours=HORIZON_H)
    actual = select(
        f"SELECT region, metric, ts, value FROM grid_hourly WHERE region IN ({listed}) "
        f"AND ts >= {sql_ts(first)} AND ts < {sql_ts(end)} ORDER BY ts",
        ["region", "metric", "ts", "value"],
    ).copy()
    actual["ts"] = utc(actual.ts)
    fig, means = behind_chart(job, origin, fc, actual, model)

    def mean(region: str, metric: str, window: str) -> float | None:
        hit = [m["mean"] for m in means if (m["region"], m["metric"], m["window"]) == (region, metric, window)]
        return hit[0] if hit else None

    placed = job.action != "unschedulable" and len(list(job.hours)) > 0
    cells = []
    if placed:
        when = f"{len(list(job.hours))} h from {fmt_ts(job.start_ts)} UTC"
        for metric, label in (("price_eur_mwh", "price"), ("carbon_g_kwh", "carbon intensity")):
            plan, base = mean(str(job.region), metric, "scheduled"), mean(str(job.home_region), metric, "start-now")
            unit = METRIC_UNIT[metric]
            if plan is None:
                continue
            side = f"against {num(base, 1)} starting now in {job.home_region}" if base is not None else ""
            cells.append(tile(f"Mean {label}, scheduled hours in {job.region}",
                              f"{num(plan, 1)} <small>{unit}</small>", side=side,
                              foot=f"Timestral q50, or the published price where one exists | {when}"))
        cells.append(tile(
            "This job, cost plus carbon", f"{num(job.saving_pct_q50, 1)}<small>% saved at q50</small>",
            side=f"{num(job.saving_pct_q90, 1)}% at q90",
            foot=f"Costed at {job.risk_quantile} | deadline {fmt_ts(job.deadline)} UTC"))
        tiles(cells)
    else:
        note("Not scheduled", "This job could not be placed before its deadline, so no hours are shaded.", warn=True)
    show(fig)
    if job.reason:
        note("Solver reason", esc(job.reason))
    st.caption(
        "Hourly values, UTC. Line: Timestral median (q50). Band: q10 to q90, where Timestral expects 8 in 10 actual "
        "values. Square markers: values already published when the forecast was made (day-ahead prices for the next "
        "day); the solver takes them as they are, so all three quantiles equal the published number there. Outlined "
        "green block: the hours this proposal schedules. Dotted grey block: the same job started now at home. Dashed "
        "vertical line: the job's deadline. Carbon intensity arrives with a lag of a few hours, hence the gap before "
        "the origin.")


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
            textfont={"color": "white", "size": 13},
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
            marker={"symbol": "line-ns", "size": 24, "color": DEADLINE, "line": {"width": 3.5, "color": DEADLINE}},
            hovertemplate="<b>%{y}</b><br>Deadline %{x|%a %d %b %H:%M} UTC<extra></extra>",
        ))
    style(fig, height=120 + 38 * len(items))
    start = to_utc(origin).tz_localize(None)
    fig.update_layout(barmode="overlay", bargap=0.22, legend_title_text="Region (also written on each bar)",
                      legend={"y": 1.07}, margin={"t": 64})
    fig.update_xaxes(type="date", title_text="Time (UTC)", tickformat="%a %d %b<br>%H:%M",
                     range=[start - pd.Timedelta(hours=2), start + pd.Timedelta(hours=HORIZON_H + 3)])
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], title_text="")
    mark_time(fig, origin, "Scheduling time")
    return fig


def judge_panel(df: pd.DataFrame) -> None:
    card_title("LLM-judge scores")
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
    card_title("3 Approve: human decision")
    if last is not None:
        remark = f" Note: {esc(last.remark)}" if last.remark else ""
        raw(f"{pill(status, status)} by <b>{esc(last.who)}</b> on {fmt_ts(last.at_ts)} UTC.{remark}")
    else:
        raw(f"{pill('pending_approval', 'pending_approval')} No human has decided yet.")
    note("Nothing is dispatched", "Approving or rejecting only records a decision in ClickHouse (table "
         "<code>approvals</code>, append-only). No job is sent to any cluster.")
    box = st.container() if last is None else st.expander("Record a new decision (the latest one counts)")
    with box, st.form(f"decide-{pid}", border=False):
        who = st.text_input("Your name (required)", key=f"who-{pid}")
        remark = st.text_area("Note (optional)", key=f"note-{pid}", height=68)
        left, right = st.columns(2)
        approve = left.form_submit_button("Approve", width="stretch", type="primary")
        reject = right.form_submit_button("Reject", width="stretch")
    if approve or reject:
        if not who.strip():
            st.warning("Enter your name to record a decision.")
            return
        verdict = "approved" if approve else "rejected"
        try:
            proposals.decide(database(), pid, verdict, who.strip(), remark.strip())
        except Exception as exc:  # noqa: BLE001  (shown to the user, never a traceback)
            st.error(f"The decision was not recorded: {exc}")
            return
        st.cache_data.clear()
        st.session_state["flash"] = f"{pid} {verdict} by {who.strip()}. Decision recorded; no job was dispatched."
        st.rerun()


def page_proposal() -> None:
    hero("Proposal")
    plist = proposal_list()
    if plist.empty:
        st.info("No proposal yet. Run `carbonsched solve` or `carbonsched run` to create one.")
        return
    log = decisions()
    ids = plist.pid.tolist()
    by_agents = plist[plist.author == "agents"]
    default = by_agents.pid.iloc[0] if len(by_agents) else ids[0]
    wanted = st.session_state.pop("pick_next", None)
    if wanted is None and "pick" not in st.session_state:  # deep link, e.g. ?proposal=P-8c2a1eed
        wanted = st.query_params.get("proposal")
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
    run = str(head.forecast_run or "")
    fc, source = run_forecast(run, origin)
    judged = judge_scores(pid)
    items = select(
        f"SELECT * FROM schedule_items WHERE proposal_id = '{safe(pid)}' ORDER BY job_id",
        proposals.ITEM_COLUMNS,
    )
    if not items.empty:
        queue = job_queue()
        items = items.merge(
            queue[["job_id", "name", "priority", "deadline_h", "pausable", "home_region", "duration_h"]],
            on="job_id", how="left")
        items["name"] = items["name"].fillna("")
        items["home_region"] = items["home_region"].fillna(items["region"])
        items["deadline"] = origin + pd.to_timedelta(items.deadline_h.astype(float), unit="h")

    stage_cards(head, origin, fc, source, items, judged, status, last)
    raw(f'<div class="ftp-meta">Proposal <b>{esc(pid)}</b>, written by <b>{esc(head.author)}</b> on '
        f'{fmt_ts(head.created)} UTC. Scheduling time <b>{fmt_ts(origin)} UTC</b>, next {HORIZON_H} hours. '
        f'Carbon price <b>EUR {num(head.carbon_price, 0)}</b> per tonne CO2eq. '
        'All times are UTC.</div>')

    replay = replay_summary()
    kpi_tiles(totals, items)
    scores = backtest_summary()
    if replay:
        cover = ""
        if not scores.empty:
            held = 100 * (scores.coverage_80 * scores.points).sum() / scores.points.sum()
            cover = (f" The Timestral 80% interval held {held:.0f}% of actuals in the backtest, so the q90 figures "
                     "are slightly optimistic.")
        note("Measured, not forecast",
             f"the same solver replayed on {replay['origins']:.0f} past days and costed with what really happened "
             f"saved <b>{num(replay['cost_saving_pct'], 1)}%</b> of cost against run-now (10th to 90th percentile of "
             f"days: {num(replay['cost_saving_pct_p10'], 1)}% to {num(replay['cost_saving_pct_p90'], 1)}%) and "
             f"<b>{num(replay['co2_saving_pct'], 1)}%</b> of emissions ({num(replay['co2_saving_pct_p10'], 1)}% to "
             f"{num(replay['co2_saving_pct_p90'], 1)}%).{cover} Details in the Evidence view.")

    if not items.empty:
        behind_section(items, origin, fc, source, run)

    section("Recommendation and decision", stage="2 Prescribe > 3 Approve",
            sub="The drafter agent writes the recommendation from the solver's schedule and the critic's findings. "
                "A human reads it and decides.")
    left, right = st.columns([3, 2])
    with left.container(key="doc"):
        card_title("Drafted recommendation")
        if head.body:
            raw("Critic verdict " + (pill(head.verdict, head.verdict) if head.verdict else pill("none"))
                + f" &nbsp; Status {pill(status, status)}")
            # Keep the drafter's line breaks: one job per line reads far better than a wall of text.
            st.markdown("\n".join(line if line.lstrip().startswith("|") else line + "  "
                                  for line in md(head.body).splitlines()))
        else:
            st.caption("No text: this proposal came from the solver alone, without the drafter agent.")
    with right:
        with st.container(border=True):
            decision_panel(pid, status, last)
        with st.container(border=True):
            judge_panel(judged)
        if head.trace:
            url = tracing.trace_url(head.trace)
            if url:
                st.link_button("Open the Langfuse trace of this run", url)
            else:
                st.caption(f"Langfuse is not configured. Trace id: {head.trace}")

    if items.empty:
        st.info("This proposal has no schedule items.")
        return

    section("Timeline", stage="2 Prescribe", sub="Where and when each job runs under this proposal.")
    show(gantt(items, origin))
    st.caption("One row per job, bars are scheduled hours (UTC), coloured and labelled by region. Pausable jobs can "
               "have several bars. The vertical tick is the job's deadline: scheduling time plus the job's deadline "
               "in hours from the `jobs` table.")

    section("Per job: median, q90 and the reason", stage="2 Prescribe",
            sub="Costs and emissions are computed from the Timestral forecast of the run named above.")
    track = replay_by_job()
    if not track.empty:
        items = items.merge(track[["job_id", "origins", "times_worse_than_now"]], on="job_id", how="left")
    else:
        items = items.assign(origins=float("nan"), times_worse_than_now=float("nan"))
    placed = items.action != "unschedulable"
    table = pd.DataFrame({
        "Job": items.job_id, "Name": items.name,
        "Action": items.action.map(lambda a: ACTION_LABEL.get(a, a)), "Home": items.home_region,
        "Region": items.region,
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
        table, hide_index=True, width="stretch", height=38 * (len(table) + 1) + 4,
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

def forecast_chart(region: str, metric: str, fc: pd.DataFrame, actual: pd.DataFrame, origin: pd.Timestamp,
                   model: str) -> go.Figure:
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
                                 line={"color": PUBLISHED, "width": 2}, marker={"size": 5, "symbol": "square"},
                                 hovertemplate="%{x|%a %d %b %H:%M} UTC<br>published %{y:.1f} " + unit
                                 + "<extra></extra>"))
    if not f.empty:
        x = naive(f.ts)
        fig.add_trace(go.Scatter(x=x, y=f.q10, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=f.q90, mode="lines", line={"width": 0}, fill="tonexty", fillcolor=BAND,
                                 name=f"Timestral {model} q10 to q90 (80% interval)", customdata=f.q10,
                                 hovertemplate="q10 %{customdata:.1f}, q90 %{y:.1f} " + unit + "<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=f.q50, mode="lines", name=f"Timestral {model} q50 (median)",
                                 line={"color": ACCENT, "width": 3},
                                 hovertemplate="%{x|%a %d %b %H:%M} UTC<br>q50 %{y:.1f} " + unit + "<extra></extra>"))
    style(fig, height=380, title=f"<b>{METRIC_LABEL[metric]}, {region}</b>: Timestral forecast ({model}) and actuals")
    fig.update_layout(hovermode="x unified", legend={"y": -0.36, "yanchor": "top"})
    fig.update_xaxes(title_text="Time (UTC)", tickformat="%a %d %b<br>%H:%M")
    fig.update_yaxes(title_text=f"{METRIC_LABEL[metric]} ({unit})")
    mark_time(fig, origin, "Forecast origin")
    return fig


def page_forecast() -> None:
    hero("Forecast")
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
    model = str(latest.model_name[0])
    timestral_tag(model, latest.made[0], run, "latest live forecast")
    bt = backtest_headline()
    tiles([
        tile("Model", "Timestral", side=esc(model), foot="One call per run, all series in one batch"),
        tile("Forecast origin", f"{to_utc(origin):%H:%M} <small>UTC</small>", side=f"{to_utc(origin):%a %d %b}",
             foot=f"Made {fmt_ts(latest.made[0])} UTC"),
        tile("Stored", f"{fc.groupby(['region', 'metric']).ngroups} <small>series</small>",
             side=f"{len(fc):,} hourly points", foot=f"Up to {HORIZON_H} hours ahead, quantiles q10 / q50 / q90"),
        tile("Backtest, 80% interval", f"{bt['coverage']:.0f}<small>% covered</small>" if bt else "n/a",
             side="target 80%", foot="Share of actuals inside q10 to q90. Details in the Evidence view"),
    ])
    st.caption("The shaded band is q10 to q90: Timestral expects 8 in 10 actual values inside it. All times are UTC.")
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
        show(forecast_chart(region, metric, fc, actual, origin, model))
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

    section(f"Regions compared, next {HORIZON_H} hours", stage="1 Forecast",
            sub=f"Mean of the Timestral {esc(model)} forecast per region: what the solver chooses between.")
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
        marker={"color": ACCENT, "size": 11}, textfont={"size": 15},
        error_x={"type": "data", "symmetric": False, "array": comp.price_q90 - comp.price_q50,
                 "arrayminus": comp.price_q50 - comp.price_q10, "color": BASE_1, "thickness": 1},
        error_y={"type": "data", "symmetric": False, "array": comp.carbon_q90 - comp.carbon_q50,
                 "arrayminus": comp.carbon_q50 - comp.carbon_q10, "color": BASE_1, "thickness": 1},
        hovertemplate="<b>%{text}</b><br>price %{x:.1f} EUR/MWh<br>carbon %{y:.0f} gCO2eq/kWh<extra></extra>",
    ))
    style(fig, height=440)
    fig.update_xaxes(title_text=f"Mean price over {HORIZON_H} h, Timestral q50 (EUR/MWh)")
    fig.update_yaxes(title_text="Mean carbon intensity, Timestral q50 (gCO2eq/kWh)")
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
    hero("Evidence")
    note("Honest finding", "against the no-forecast baseline, the Timestral forecast adds cost saving, not carbon "
         "saving. Almost all of the emissions saving comes from moving jobs to cleaner grids, which the solver "
         "also does without a forecast.")

    section("Forecast backtest", stage="1 Forecast",
            sub="Is Timestral better than a naive forecast, and can its q10 to q90 band be trusted?")
    scores = backtest_summary()
    if scores.empty:
        st.info("No backtest scores yet. Run `carbonsched backtest`.")
    else:
        win = backtest_window()
        timestral_tag(settings.timestral_model, None, "",
                      f"backtest: {win.get('origins', 0)} rolling-origin forecasts, {win.get('series', 0)} series, "
                      f"{win.get('forecast_points', 0):,} points")
        bt = backtest_headline()
        per_metric = scores.groupby("metric").agg(both=("series_beating_both", "min"), total=("series", "max"))
        tiles([
            tile("Price error against naive 24h", f"{bt.get('price', float('nan')):.0f}<small>% lower</small>",
                 foot="Timestral MAE, all horizons, points-weighted"),
            tile("Carbon error against naive 24h", f"{bt.get('carbon', float('nan')):.0f}<small>% lower</small>",
                 foot="Timestral MAE, all horizons, points-weighted"),
            tile("80% interval coverage", f"{bt['coverage']:.1f}<small>%</small>", side="target 80%",
                 foot="Share of actuals inside the Timestral q10 to q90 band. Slightly too narrow: treat q90 as a "
                      "little optimistic", warn=bt["coverage"] < 78),
            tile("Series beating both baselines",
                 f"{int(per_metric.both.sum())} <small>of {int(per_metric.total.sum())}</small>",
                 foot="Lower MAE than naive 24h and naive 168h at every horizon"),
        ])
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
        style(fig, height=430).update_layout(barmode="group", margin={"t": 56},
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
                marker={"symbol": symbol, "size": 10}, textfont={"size": 14},
            ))
        cov.add_hline(y=0.80, line={"color": PUBLISHED, "width": 2, "dash": "dash"}, annotation_text="Target 0.80",
                      annotation_position="top right", annotation_font_color=PUBLISHED)
        style(cov, height=430, title="Coverage of the Timestral q10 to q90 band")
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

    section("Decision replay", stage="2 Prescribe",
            sub="Did scheduling on the Timestral forecast pay off once the real prices and carbon intensity were in?")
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
    tiles([
        tile("Cost saving the forecast adds",
             f"{rep['cost_saving_pct'] - rep['static_cost_saving_pct']:.1f} <small>points</small>",
             foot="Timestral forecast + solver against the no-forecast solver, both against start-now"),
        tile("Emissions saving the forecast adds",
             f"{rep['co2_saving_pct'] - rep['static_co2_saving_pct']:+.1f} <small>points</small>",
             foot="Close to zero or negative: the carbon gain comes from moving jobs, not from the forecast"),
        tile("Share of perfect-foresight gain captured",
             f"{num(rep['pct_of_oracle_gain_captured'], 1)}<small>%</small>",
             foot="On cost plus carbon at the internal carbon price. The solver is greedy, so this is the ceiling of "
                  "the policy, not a global optimum"),
        tile("Days worse than the no-forecast baseline",
             f"{rep['days_worse_than_static']:.0f} <small>of {rep['origins']:.0f}</small>",
             side=f"{rep['days_worse_than_now']:.0f} worse than start-now",
             foot="Measured on cost plus carbon", warn=rep["days_worse_than_static"] > 0),
    ])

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
                marker={"symbol": symbol, "size": 6},
                hovertemplate=f"{label}<br>%{{x|%d %b %Y}}: %{{y:,.0f}} {unit}<extra></extra>",
            ), row=1, col=i)
            if view == "Cumulative" and suffix == "eur":
                fig.add_annotation(x=x.iloc[-1], y=float(y.iloc[-1]), text=f" {key}", showarrow=False, xanchor="left",
                                   font={"size": 11, "color": colour}, row=1, col=i)
        fig.update_yaxes(title_text=f"{view} {unit}", rangemode="tozero", row=1, col=i)
        fig.update_xaxes(title_text="Replay day (origin at 00:00 UTC)", row=1, col=i)
    style(fig, height=480).update_layout(margin={"t": 56, "r": 60}, legend={"y": -0.25, "yanchor": "top"})
    show(fig)
    st.caption(f"Replay `{eval_id}`, {len(daily)} days, 12-job synthetic queue. Line labels: now = start now at home; "
               "static = solver on each region's trailing 7-day mean, no forecast; plan = Timestral forecast + solver; "
               "oracle = the same greedy solver given the actuals. Dash and marker differ per schedule. On cost the "
               "plan sits between static and oracle; on emissions plan, static and oracle are nearly the same line.")

    section("Per job in the replay", stage="2 Prescribe")
    track = replay_by_job()
    if track.empty:
        st.info("No per-job replay rows.")
        return
    names = job_queue()[["job_id", "name"]]
    st.dataframe(
        track.merge(names, on="job_id", how="left")[["job_id", "name", "origins", "times_shifted", "cost_saving_pct",
                                                      "co2_saving_pct", "times_worse_than_now"]],
        hide_index=True, width="stretch", height=38 * (len(track) + 1) + 4,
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
    hero("Agent runs")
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
    section(f"Transcript: {len(shown)} of {len(steps)} steps", stage="2 Prescribe")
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
        raw(f'<div class="ftp-brand">{THEME}</div>'
            '<div class="ftp-brand-sub">Carbon- and price-aware GPU job scheduler</div>')
        if "page" not in st.session_state:  # deep link, e.g. ?view=Evidence
            asked = st.query_params.get("view", PAGES[0])
            st.session_state["page"] = asked if asked in PAGES else PAGES[0]
        page = st.radio("View", PAGES, key="page")
        st.divider()
        orchestrator = settings.orchestrator_model
        raw('<div class="ftp-card-title">Stack</div><div class="ftp-stack">'
            f'<span class="n">Timestral</span><span class="r">forecasts<small><code>{esc(settings.timestral_model)}'
            f'</code>, q10 / q50 / q90, {HORIZON_H} h ahead</small></span>'
            f'<span class="n">{esc(model_name(orchestrator))}</span><span class="r">orchestrates<small>'
            f'<code>{esc(orchestrator)}</code>, with critic, drafter and judge</small></span>'
            '<span class="n">ClickHouse</span><span class="r">stores<small>data, forecasts, agent outputs, '
            'decisions</small></span>'
            '<span class="n">Langfuse</span><span class="r">traces<small>every LLM call, tool call and score'
            '</small></span></div>')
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
    st.set_page_config(page_title=f"{THEME}: carbon-aware job scheduler", layout="wide")
    raw(CSS)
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
