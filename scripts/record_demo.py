"""Record the demo video by driving headless Chrome over the DevTools protocol.

    uv run python scripts/record_demo.py --log /tmp/demo_run.log --out demo.mp4

Needs Google Chrome, ffmpeg and a dashboard already running (`uv run carbonsched ui`).
Every frame is a screenshot, so scrolling is smooth and the result does not depend on machine speed.
The terminal scene replays the saved output of a real `carbonsched demo` run; it does not start one.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H, FPS = 1600, 900, 25

CAPTION_JS = """
(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:2147483647;padding:18px 48px;' +
      'background:rgba(14,26,23,0.93);color:#fff;font:500 25px/1.35 -apple-system,Helvetica,Arial,sans-serif;' +
      'text-align:center;letter-spacing:0.1px;box-shadow:0 -2px 12px rgba(0,0,0,0.25)';
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.style.display = text ? 'block' : 'none';
}
"""

SCROLLER_JS = """
(() => {
  // Streamlit scrolls its main pane, not the document. Fall back to the tallest scrollable element.
  let best = document.querySelector('[data-testid=stMain]') || document.querySelector('section.main');
  if (!best || best.scrollHeight - best.clientHeight < 10) {
    best = document.scrollingElement;
    let room = best.scrollHeight - best.clientHeight;
    for (const el of document.querySelectorAll('section, div')) {
      if (el.closest('[data-testid=stSidebar]')) continue;
      const r = el.scrollHeight - el.clientHeight, oy = getComputedStyle(el).overflowY;
      if (r > room && (oy === 'auto' || oy === 'scroll')) { best = el; room = r; }
    }
  }
  window.__scroller = best;
  // Hide developer chrome that is not part of the app: the toolbar and Streamlit's own tip pop-ups.
  const style = document.createElement('style');
  style.textContent = '[data-testid=stToolbar],[data-testid=stDecoration],[data-testid=stStatusWidget]{display:none!important}';
  document.head.appendChild(style);
  for (const el of document.querySelectorAll('div')) {
    if (el.children.length < 6 && (el.textContent || '').trim().startsWith('Help agents write better apps')) {
      let box = el;
      while (box.parentElement && getComputedStyle(box).position !== 'fixed' && box.parentElement !== document.body) box = box.parentElement;
      box.style.display = 'none';
    }
  }
  return best.scrollHeight - best.clientHeight;
})()
"""

CARD_CSS = """
html,body{margin:0;height:100%;background:#0e1a17;color:#fff;font-family:-apple-system,Helvetica,Arial,sans-serif}
.wrap{height:100%;display:flex;flex-direction:column;justify-content:center;padding:0 120px;box-sizing:border-box}
.kicker{color:#7fd1b9;font-size:26px;letter-spacing:4px;text-transform:uppercase;font-weight:600}
h1{font-size:68px;line-height:1.1;margin:22px 0 26px;font-weight:700}
p{font-size:30px;line-height:1.45;color:#d5e4df;margin:0 0 14px;max-width:1250px}
.row{display:flex;gap:22px;margin-top:38px}
.card{flex:1;background:#16302a;border:1px solid #2c5248;border-radius:14px;padding:24px 26px}
.card b{display:block;font-size:44px;color:#fff;margin-bottom:6px}
.card span{font-size:21px;color:#b9cfc8;line-height:1.35;display:block}
.step{font-size:20px;color:#7fd1b9;letter-spacing:2px;font-weight:700;margin-bottom:10px;display:block}
.term{background:#0b1210;height:100%;padding:34px 44px 110px;box-sizing:border-box;overflow:hidden}
.term pre{margin:0;font:17.5px/1.36 Menlo,Monaco,monospace;color:#d8e6e1;white-space:pre}
.term .cmd{color:#7fd1b9;font-weight:700}
"""


class Recorder:
    def __init__(self, workdir: Path) -> None:
        self.dir = workdir
        self.frames: list[tuple[Path, float]] = []
        self.n = 0
        self.proc = subprocess.Popen(
            [CHROME, "--headless=new", "--remote-debugging-port=9334", f"--window-size={W},{H}", "--hide-scrollbars",
             "--force-device-scale-factor=1", f"--user-data-dir={workdir / 'profile'}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen("http://localhost:9334/json"))
                break
            except OSError:
                time.sleep(0.5)
        page = next(t for t in tabs if t["type"] == "page")
        self.ws = connect(page["webSocketDebuggerUrl"], max_size=None).__enter__()
        self.msg = 0
        self.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)

    def call(self, method: str, **params):
        self.msg += 1
        self.ws.send(json.dumps({"id": self.msg, "method": method, "params": params}))
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("id") == self.msg:
                return reply.get("result", {})

    def js(self, expression: str):
        return self.call("Runtime.evaluate", expression=expression, returnByValue=True).get("result", {}).get("value")

    def shot(self, seconds: float) -> None:
        data = self.call("Page.captureScreenshot", format="jpeg", quality=93)["data"]
        path = self.dir / f"f{self.n:05d}.jpg"
        path.write_bytes(base64.b64decode(data))
        self.frames.append((path, seconds))
        self.n += 1

    def caption(self, text: str) -> None:
        self.js(f"({CAPTION_JS})({json.dumps(text)})")

    def goto(self, url: str, settle: float = 2.0) -> None:
        self.call("Page.navigate", url=url)
        time.sleep(1.0)
        if url.startswith("http"):
            # Streamlit: wait until the app has rendered and stopped running.
            for _ in range(120):
                busy = self.js(
                    "document.querySelectorAll('[data-testid=stSkeleton]').length"
                    " + document.querySelectorAll('[data-testid=stStatusWidget]').length"
                    " + (document.querySelector('[data-testid=stAppViewContainer]') ? 0 : 1)")
                if busy == 0:
                    break
                time.sleep(0.5)
        time.sleep(settle)
        self.room = self.js(SCROLLER_JS)

    def offset_of(self, text: str) -> float | None:
        """Scroll position that puts the first heading or label containing `text` near the top."""
        return self.js(f"""
        (() => {{
          const want = {json.dumps(text.lower())};
          const els = [...document.querySelectorAll('h1,h2,h3,h4,p,div,span')]
            .filter(e => e.children.length < 3 && (e.textContent || '').trim().toLowerCase().startsWith(want));
          if (!els.length) return null;
          const s = window.__scroller;
          return els[0].getBoundingClientRect().top - s.getBoundingClientRect().top + s.scrollTop - 90;
        }})()""")

    def scroll(self, target: float, seconds: float) -> None:
        start = self.js("window.__scroller.scrollTop") or 0
        limit = self.js("window.__scroller.scrollHeight - window.__scroller.clientHeight") or 0
        target = max(0.0, min(float(target), float(limit)))
        steps = max(1, int(seconds * FPS))
        for i in range(1, steps + 1):
            t = i / steps
            ease = t * t * (3 - 2 * t)
            self.js(f"window.__scroller.scrollTop = {start + (target - start) * ease}")
            self.shot(1 / FPS)

    def hold(self, seconds: float) -> None:
        self.shot(seconds)

    def card(self, body: str, caption: str, seconds: float) -> None:
        path = self.dir / f"card{self.n}.html"
        path.write_text(f"<html><head><meta charset='utf-8'><style>{CARD_CSS}</style></head><body>{body}</body></html>")
        self.goto(path.as_uri(), settle=0.4)
        self.caption(caption)
        self.hold(seconds)

    def terminal(self, command: str, text: str, caption: str, seconds: float, hold: float) -> None:
        """Reveal saved terminal output line by line."""
        path = self.dir / f"term{self.n}.html"
        path.write_text(f"<html><head><meta charset='utf-8'><style>{CARD_CSS}</style></head><body><div class='term'>"
                        f"<pre><span class='cmd'>$ {html.escape(command)}</span>\n<span id='out'></span></pre></div>"
                        "</body></html>")
        self.goto(path.as_uri(), settle=0.3)
        self.caption(caption)
        lines = text.splitlines()
        steps = max(1, int(seconds * FPS))
        for i in range(1, steps + 1):
            shown = "\n".join(lines[: max(1, round(len(lines) * i / steps))][-36:])
            self.js(f"document.getElementById('out').textContent = {json.dumps(shown)}")
            self.shot(1 / FPS)
        self.hold(hold)

    def render(self, out: Path) -> None:
        listing = self.dir / "frames.txt"
        with listing.open("w") as fh:
            for path, seconds in self.frames:
                fh.write(f"file '{path}'\nduration {seconds:.4f}\n")
            fh.write(f"file '{self.frames[-1][0]}'\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos,format=yuv420p", "-c:v", "libx264",
                        "-preset", "slow", "-crf", "20", "-movflags", "+faststart", str(out)], check=True)

    def close(self) -> None:
        self.ws.close()
        self.proc.terminate()


def clean_log(path: Path) -> tuple[str, str]:
    """Split a saved `carbonsched demo` log into (trigger part, orchestrator answer)."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text())
    head, _, rest = text.partition("─ Orchestrator ─")
    answer = rest.split("\n", 1)[1] if "\n" in rest else rest
    answer = re.split(r"\n\s+Run\s*\n", answer)[0]
    return head.rstrip("─ \n"), answer.strip("\n")


def wrap(text: str, width: int = 122) -> str:
    import textwrap

    paragraphs = re.split(r"\n\s*\n", text)
    out = []
    for para in paragraphs:
        lines, block = para.splitlines(), []
        for line in lines:  # rich hard-wrapped the log; rejoin continuation lines, keep bullets and headings apart
            if block and not re.match(r"\s*([-*#|]|\d+\.)", line) and not block[-1].rstrip().endswith(":"):
                block[-1] = block[-1].rstrip() + " " + line.strip()
            else:
                block.append(line.rstrip())
        out.append("\n".join(textwrap.fill(b, width, subsequent_indent="  ") for b in block))
    return "\n\n".join(out)


def title_card() -> str:
    return """<div class='wrap'><div class='kicker'>Ahead of Time hackathon &middot; open track</div>
    <h1>Carbon- and price-aware<br>LLM job scheduler</h1>
    <p>Forecast, then prescribe: when and where to run each GPU job so it costs less and emits less.</p>
    <div class='row'>
      <div class='card'><span class='step'>1 &nbsp;FORECAST</span><b>Timestral</b><span>Electricity price and carbon
        intensity, 14 countries, 72 hours ahead, with q10 / q50 / q90</span></div>
      <div class='card'><span class='step'>2 &nbsp;PRESCRIBE</span><b>Mistral Large 4</b><span>Orchestrator, data agent,
        solver, critic, drafter and judge write a schedule proposal</span></div>
      <div class='card'><span class='step'>3 &nbsp;APPROVE</span><b>A human</b><span>Nothing is dispatched. Everything is
        stored in ClickHouse and traced in Langfuse</span></div>
    </div></div>"""


def trigger_card() -> str:
    return """<div class='wrap'><div class='kicker'>Live trigger</div>
    <h1>An urgent job lands in the queue</h1>
    <p>J13 urgent-safety-finetune &middot; priority 1 &middot; 16 GPUs for 10 hours &middot; due in 20 hours</p>
    <p>Home region Germany. Also allowed in France, Sweden and Finland.</p>
    <div class='row'>
      <div class='card'><span class='step'>REAL, LIVE</span><span>Day-ahead prices, carbon intensity and the Timestral
        forecast</span></div>
      <div class='card'><span class='step'>SYNTHETIC</span><span>The job queue, GPU capacity per region and the
        internal carbon price</span></div>
    </div></div>"""


def end_card() -> str:
    return """<div class='wrap'><div class='kicker'>Measured on 56 held-out days</div>
    <h1>Evidence, with the misses</h1>
    <div class='row'>
      <div class='card'><b>29 of 29</b><span>series where Timestral beats both naive baselines, at every horizon</span></div>
      <div class='card'><b>24.7%</b><span>cost saved against starting now; a solver with no forecast saves 18.5%</span></div>
      <div class='card'><b>69.8%</b><span>CO2 saved; the no-forecast solver saves the same, so the forecast adds cost
        saving, not carbon</span></div>
      <div class='card'><b>77%</b><span>of actuals inside the 80% interval: the ranges are slightly too narrow</span></div>
    </div>
    <p style='margin-top:44px'>github.com/matteopilotto/carbon-aware-llm-scheduler</p></div>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True, help="Saved output of a real `carbonsched demo` run")
    ap.add_argument("--out", type=Path, default=Path("demo.mp4"))
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--proposal", default="P-0ac60081", help="Proposal to show; should match the log")
    ap.add_argument("--only", default="", help="'cards' records only the scenes that need no dashboard")
    args = ap.parse_args()
    _, answer = clean_log(args.log)
    with tempfile.TemporaryDirectory() as tmp:
        rec = Recorder(Path(tmp))
        try:
            rec.card(title_card(), "", 6.5)
            rec.card(trigger_card(), "The demo starts with a trigger: a priority-1 job arrives while the queue is "
                                     "already planned.", 6.5)
            rec.terminal("carbonsched demo", wrap(answer.replace("**", "")),
                         "Real run output, replayed faster. Live, the agents take two to five minutes.", 10.0, 5.0)
            if args.only != "cards":
                dashboard_scenes(rec, args.url, args.proposal)
            rec.card(end_card(), "", 8.0)
            rec.render(args.out)
        finally:
            rec.close()
    total = sum(s for _, s in rec.frames)
    print(f"{args.out}: {total:.0f} s, {len(rec.frames)} frames")


def dashboard_scenes(rec: Recorder, url: str, proposal: str) -> None:
    def section(heading: str, caption: str, hold: float, glide: float = 1.6) -> None:
        target = rec.offset_of(heading)
        rec.caption(caption)
        if target is not None:
            rec.scroll(target, glide)
        rec.hold(hold)

    rec.goto(f"{url}/?view=Proposal&proposal={proposal}", settle=4.0)
    rec.caption("Forecast, then prescribe: Timestral forecasts, Mistral agents decide, a human approves.")
    rec.hold(7.5)
    section("Electricity cost", "Every number carries its range: the median, and the q90 right beside it, against "
                                "starting every job now.", 6.0)
    section("Forecast behind this decision", "Forecast, then prescribe, made visible: the Timestral forecast the "
                                             "solver read for each job.", 4.5)
    rec.caption("J13 moves from Germany to Finland for the outlined hours, before its deadline: lower price, far "
                "lower carbon intensity.")
    rec.scroll((rec.js("window.__scroller.scrollTop") or 0) + 400, 1.6)
    rec.hold(8.0)
    section("Recommendation and decision", "The critic escalates: a priority-1 job would leave its home country. "
                                           "The agents stop and ask; nothing is dispatched.", 8.5)
    rec.caption("An LLM judge scores the recommendation against the evidence, and a coded check verifies its numbers.")
    rec.hold(5.5)
    section("Timeline", "13 jobs placed across regions within GPU capacity, each before its deadline.", 5.5)

    rec.goto(f"{url}/?view=Forecast", settle=4.0)
    rec.caption("Timestral forecasts per region: the q10 to q90 band, with published day-ahead prices marked.")
    rec.hold(5.5)

    rec.goto(f"{url}/?view=Evidence", settle=4.0)
    rec.caption("Backtest on 56 held-out days: Timestral beats both naive baselines on all 29 series.")
    rec.hold(3.0)
    section("Forecast backtest", "Backtest on 56 held-out days: Timestral beats both naive baselines on all 29 "
                                 "series.", 5.0)
    section("Decision replay", "Replayed over 51 days at real prices: 24.7% cheaper than starting now. A solver with "
                               "no forecast gets 18.5%, and the same carbon saving.", 9.0)

    rec.goto(f"{url}/?view=Agent%20runs", settle=4.0)
    rec.caption("Every agent step, SQL query and token count is stored in ClickHouse and traced in Langfuse.")
    rec.hold(6.0)


if __name__ == "__main__":
    main()
