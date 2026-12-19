"""Dashboard: learn how the agent works, start a dry run, watch it live, read the answer, test it on several samples.

    uv run streamlit run src/microscopy/dashboard/app.py

Written for experimenters, not programmers: plain words, units an experimenter reads (nm, µm), a scale bar on
every frame, and every number explained. Reads only trace.jsonl files and frame PNGs (runs/**/ + the shipped
example). The one exception: the Run buttons start `python -m microscopy.orchestrator` as a subprocess,
always a dry run: it never passes the scored-run flags. No API key needed for --source fake.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from microscopy import challenges, config
from microscopy.dashboard import data
from microscopy.dashboard.data import list_traces, load, state_at

st.set_page_config(page_title="SEM measurement agent", layout="wide")
ss = st.session_state
LOG_DIR = config.RUNS_DIR / ".dashboard"  # stdout/stderr of runs started here (runs/ is git-ignored)
VIEWS = ("Run", "History", "Learn")
LIVE_REFRESH_S = 1.0  # TASK.md: the live view refreshes at least once a second

# Widget state can only be changed before the widget is drawn, so callbacks and fragments leave requests here.
for key in ("trace", "live", "view"):
    if f"next_{key}" in ss:
        ss[key] = ss.pop(f"next_{key}")
ss.setdefault("view", "Run")
ss.setdefault("live", False)
ss.setdefault("queue", [])  # seeds still to run in a test on several samples
if "restored" not in ss:  # first run of this page: reopen what the dark-mode reload carried in the URL
    ss.restored = True
    ss.restore_trace = st.query_params.pop("trace", None)
    if st.query_params.get("view") in VIEWS:
        ss.view = st.query_params.pop("view")


@st.cache_resource
def sandbox_slot() -> dict:
    """Shared by every browser tab of this dashboard: the sandbox run in progress, if any.

    Each person has ONE sandbox; starting a second run closes the first, so only one may run at a time.
    """
    return {"proc": None}


def sandbox_busy() -> bool:
    proc = sandbox_slot()["proc"]
    return proc is not None and proc.poll() is None


def job_running() -> bool:
    job = ss.get("job")
    return job is not None and job["proc"].poll() is None


def busy() -> bool:
    """A run of this tab is going, or a test on several samples still has runs to start."""
    return job_running() or bool(ss.queue)


def start_run(challenge: str, seed: int, source: str, mode: str, batch: str | None = None,
              of: tuple[int, int] | None = None) -> None:
    cmd = data.orchestrator_cmd(challenge, seed, source, mode)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out, err = LOG_DIR / f"{stamp}-{challenge}.out", LOG_DIR / f"{stamp}-{challenge}.err"
    before = set(config.RUNS_DIR.glob("*/trace.jsonl"))
    since = time.time()
    with out.open("w") as fo, err.open("w") as fe:
        # stdin closed: any y/N prompt reads EOF = "no", and the agent runs without asking the operator.
        proc = subprocess.Popen(cmd, cwd=config.ROOT, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if source == "sandbox":
        sandbox_slot()["proc"] = proc
    ss.job = {"proc": proc, "cmd": cmd, "challenge": challenge, "seed": seed, "source": source, "mode": mode,
              "before": before, "since": since, "out": out, "err": err, "trace": None, "batch": batch, "of": of}


def start_test(challenge: str, seed: int, source: str, mode: str) -> None:
    """Test on several samples: the same challenge on the next 4 non-holdout seeds, one run after another."""
    seeds = data.test_seeds(seed)
    batch = time.strftime("%Y%m%d-%H%M%S")
    ss.queue = [(challenge, s, source, mode, batch, (k + 2, len(seeds))) for k, s in enumerate(seeds[1:])]
    start_run(challenge, seeds[0], source, mode, batch, (1, len(seeds)))


def tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(path.read_text().splitlines()[-n:])
    except OSError:
        return ""


def poll_job() -> None:
    """Attach the new trace to the view once it appears; called every second while a run is going."""
    job = ss.get("job")
    if job is None or job["trace"] is not None:
        return
    found = data.find_new_trace(job["challenge"], job["before"], job["since"])
    if found:
        job["trace"] = found
        data.write_launch(found.parent, challenge=job["challenge"], seed=job["seed"], source=job["source"],
                          mode=job["mode"], started=job["since"], batch=job["batch"])
        ss.next_trace, ss.next_live, ss.next_view = found, True, "Run"


# ---- sidebar: Run panel --------------------------------------------------------------------------------
ids = challenges.challenge_ids()
with st.sidebar:
    st.header("Run an experiment")
    challenge = st.selectbox("1 · What to measure", ids, index=ids.index("um-lens-diameter"),
                             format_func=lambda c: f"{challenges.spec(c).feature} ({c})",
                             help=data.GLOSSARY["Challenge"])
    seed = st.number_input("2 · Sample version (seed)", min_value=1, value=1, step=1, help=data.GLOSSARY["Seed"])
    if seed % config.HOLDOUT_MODULUS == 0:
        st.caption(f"Seed {seed} is a holdout seed: kept aside for the final evaluation. Fine to look at, "
                   "but don't tune the method on it.")
    source = st.radio("3 · Microscope", data.SOURCES, horizontal=True, help=data.GLOSSARY["Fake / sandbox"],
                      format_func={"fake": "simulated (fake)", "sandbox": "virtual SEM (sandbox)"}.get)
    mode = st.radio("4 · Who drives", data.MODES, horizontal=True, help=data.GLOSSARY["Scripted / agent"],
                    format_func={"scripted": "fixed script", "agent": "AI agent"}.get)
    busy_reason = data.run_blocked(source, busy(), sandbox_busy())
    if st.button("Start run", type="primary", use_container_width=True, disabled=busy_reason is not None,
                 help=busy_reason or "One dry run on this seed. The answer is never submitted."):
        start_run(challenge, int(seed), source, mode)
        st.rerun()
    test_seeds = data.test_seeds(int(seed))
    if st.button("Test on 4 samples", use_container_width=True, disabled=busy_reason is not None,
                 help=busy_reason or f"Runs seeds {', '.join(map(str, test_seeds))} one after another, then "
                                     "shows the results in History."):
        start_test(challenge, int(seed), source, mode)
        st.rerun()
    if busy_reason:
        st.caption(f"Both buttons wait: {busy_reason}.")
    st.caption("Always a dry run: this page cannot start a scored challenge or submit an answer.")

    @st.fragment(run_every=1.0 if busy() else None)
    def job_status() -> None:
        job = ss.get("job")
        if job is None:
            return
        running = job["proc"].poll() is None
        poll_job()
        if "next_trace" in ss:
            st.rerun()  # switch the main view to the new trace
        step = f"test run {job['of'][0]} of {job['of'][1]} · " if job["of"] else ""
        label = f"{step}{job['challenge']} · seed {job['seed']} · {job['source']} · {job['mode']}"
        if running:
            st.info(f"Running, {time.time() - job['since']:.0f} s so far\n\n{label}")
            return
        ok = job["proc"].returncode == 0 and job["trace"] is not None
        if job.get("shown_done") is not True:
            job["shown_done"] = True
            if job["trace"] is not None:
                ss.next_live = False  # finished: hand the slider back for scrubbing
            if ss.queue and ok:
                start_run(*ss.queue.pop(0))  # next seed of the test
            else:
                ss.queue = []  # a failed run ends the test
            st.rerun()  # re-enable Run, or follow the next test run
        if ok:
            st.success(f"Finished\n\n{label}" + ("\n\nAll 4 runs finished: the results are in **History**."
                                                  if job["of"] and job["of"][0] == job["of"][1] else ""))
        else:
            st.error(f"The run stopped with an error (exit code {job['proc'].returncode})\n\n{label}\n\n"
                     "The virtual SEM and the AI agent need keys in `.env`. Without them, use *simulated* and "
                     "*fixed script*. The program's last lines are below.")
            st.code(tail(job["err"]) or tail(job["out"]) or "(the program printed nothing)", language=None)

    job_status()

    st.divider()
    st.header("Open a run")
    traces = list_traces()
    if (back := data.trace_from_key(ss.pop("restore_trace", None), traces)) is not None:
        ss.trace = back
    if traces and ss.get("trace") not in traces:
        ss.pop("trace", None)


def dark_mode_toggle(trace: Path | None, view: str) -> None:
    """Streamlit picks its theme when the page loads, so switching reloads the page (same trace and view)."""
    st.divider()
    is_dark = st.context.theme.type == "dark"
    want = st.toggle("Dark mode", value=is_dark, disabled=busy(),
                     help="Wait for your run to finish: switching reloads the page." if busy() else
                          "Reloads the page in the other theme, on the same run.")
    if want != is_dark:
        q = data.theme_query(want, data.trace_key(trace) if trace else None, view)
        st.html(f"<script>window.location.replace(window.location.pathname + {json.dumps(q)});</script>",
                unsafe_allow_javascript=True)


view = st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed") or "Run"
st.title("SEM metrology agent")


# ---- Learn view ----------------------------------------------------------------------------------------
def how_it_works() -> None:
    st.markdown(
        "This page runs an autonomous agent on a **virtual scanning electron microscope (SEM)**. The agent has "
        "to measure one feature on a sample (a width, a spacing, a diameter ...) and report it in metres, "
        "starting from a badly misaligned microscope with the feature out of view.\n\n"
        "**Try it**\n"
        "1. In the sidebar, pick what to measure, keep *simulated* and *fixed script*, press **Start run**.\n"
        "2. Watch the steps fill in: the image the microscope sees, what the agent is doing and why, and how "
        "sure it is.\n"
        "3. Read the answer at the top, compared with the tolerance it has to meet.\n"
        "4. Press **Test on 4 samples** to run the same measurement on 4 sample versions and see how well it works "
        "across samples (**History** view).\n\n"
        "Nothing here can submit an answer to the competition: every run is a dry run.")
    st.subheader("The steps of every run")
    for key in ("align", "locate", "measure", "submit"):
        title, text = data.STAGE_INFO[key]
        st.markdown(f"**{title}** · {text}")


def glossary() -> None:
    for term, text in data.GLOSSARY.items():
        st.markdown(f"**{term}** · {text}")


if view == "Learn":
    how_it_works()
    st.subheader("Glossary")
    glossary()

if not traces:
    if view != "Learn":
        st.info("No runs yet. Pick what to measure in the sidebar and press **Start run**. New here? Open **Learn**.")
    with st.sidebar:
        dark_mode_toggle(None, view)
    st.stop()

with st.sidebar:
    path = st.selectbox("Run to show", traces, format_func=data.trace_label, key="trace",
                        help="Newest first. Runs you start appear here automatically.")
    live = st.toggle("Live (follow the run as it happens)", key="live",
                     help="Updates every second while the run is going.")
    dark_mode_toggle(path, view)


# ---- Run view ------------------------------------------------------------------------------------------
def briefing_card(challenge_id: str | None) -> None:
    if challenge_id is None:
        st.subheader("Example or benchmark run")
        st.markdown("This run is not from one of the 16 challenges, so there is no task description.")
        return
    sp = challenges.spec(challenge_id)
    st.subheader(f"Measure the {sp.feature}")
    quantity = f"a {sp.quantity}, a plain number with no unit" if sp.unit == "1" else f"a {sp.quantity} in metres"
    st.markdown(f"The answer is {quantity}. To count, it must be within **±{100 * sp.tolerance:g} %** of the "
                "true value." + (f" Note: {sp.hint}." if sp.hint else ""))
    st.caption(f"challenge `{challenge_id}` · sample: {sp.specimen}")
    with st.expander("The full brief, as the competition gives it"):
        st.write(challenges.snapshot()[challenge_id].get("brief", ""))


def stage_bar(events: list[dict]) -> None:
    prog = data.stage_progress(events)
    parts = []
    for s_ in prog.stages:
        name = data.STAGE_INFO[s_][0]
        if s_ == "submit" and "submit" in prog.done:
            parts.append("Answer submitted (done)" if prog.submitted else "Answer ready (dry run, not sent)")
        elif s_ in prog.done:
            parts.append(f"{name} (done)")
        elif s_ == prog.current:
            parts.append(f":primary[**{name} (now)**]")
        else:
            parts.append(f":gray[{name}]")
    st.markdown("  →  ".join(parts))
    if prog.current and prog.current not in prog.done:
        st.markdown(f"Now: {data.STAGE_INFO[prog.current][1]}")


def answer_and_clock(events: list[dict], challenge_id: str | None) -> None:
    sp = challenges.spec(challenge_id) if challenge_id else None
    value, conf = data.final_answer(events)
    err = data.rel_error(value, data.truth_of(events))
    st.metric("Answer", data.format_value(value, sp.unit if sp else "m") if value is not None else "Not yet",
              help="The measured value, converted from metres to the unit that reads best.")
    lines = []
    if value is None:
        lines.append("The agent is still working towards a value.")
    if conf is not None:
        lines.append(f"Confidence {conf:.2f}, {data.confidence_words(conf)}: the pipeline stops refining at "
                     f"{config.SUBMIT_CONFIDENCE:g}.")
    if err is not None and sp is not None:
        inside = "within" if abs(err) <= sp.tolerance else "outside"
        lines.append(f"Error against the true value: {100 * err:+.2f} %, {inside} the ±{100 * sp.tolerance:g} % "
                     "tolerance.")
    elif value is not None:
        lines.append("Not checked against the true value: this run does not record it.")
    lines.append(f"Time used: {data.elapsed(events):.1f} s of the {config.SUBMIT_DEADLINE_S:.0f} s limit.")
    st.markdown(" ".join(lines))


def confidence_chart(events: list[dict]) -> None:
    rows = data.timeline(events)
    if not rows:
        st.markdown("Confidence of each step: none reported yet. Steps report it when they finish.")
        return
    df = pd.DataFrame(rows, columns=["t", "module", "confidence"])  # plain names: Vega reads "[" as a path
    df["step"] = df["module"].map(lambda m: data.STAGE_INFO[m][0])
    # A judgement holds until the module makes the next one: carry each module's last value to "now".
    now = float(events[-1].get("t", 0.0))
    held = df.groupby("module", as_index=False).last().assign(t=now)
    df = pd.concat([df, held], ignore_index=True)
    mods = [m for m in data.STEP_STYLE if m in set(df["module"])]
    steps = [data.STAGE_INFO[m][0] for m in mods]
    lines = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), interpolate="step-after").encode(
        x=alt.X("t:Q", title="time since start [s]", scale=alt.Scale(domainMin=0)),  # from 0: one point reads right
        y=alt.Y("confidence:Q", title="confidence", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("step:N", title="step", sort=steps,
                        scale=alt.Scale(domain=steps, range=[data.STEP_STYLE[m][0] for m in mods])),
        shape=alt.Shape("step:N", sort=steps,
                        scale=alt.Scale(domain=steps, range=[data.STEP_STYLE[m][1] for m in mods])),
        tooltip=["t", "step", "confidence"])
    rule = alt.Chart(pd.DataFrame({"stop": [config.SUBMIT_CONFIDENCE]})).mark_rule(
        strokeDash=[4, 4], color="#888888").encode(y="stop:Q")  # gray reads in light and dark mode
    st.altair_chart((lines + rule).properties(height=200, title="Confidence of each step during the run"),
                    use_container_width=True)
    st.caption(f"Dashed line: {config.SUBMIT_CONFIDENCE:g}, the confidence at which the pipeline stops refining.")


def label_font(size: int, text: str) -> tuple[ImageFont.ImageFont, str]:
    """A font that has µ: DejaVu Sans ships with matplotlib (a project dependency). Pillow's built-in font lacks
    it, so the fallback writes 'um'."""
    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size), text
    except (ImportError, OSError):
        return ImageFont.load_default(size=size), text.replace("µ", "u")


def frame_with_scale_bar(png: Path, image_event: dict | None) -> tuple[Image.Image, str]:
    """The frame with a scale bar drawn on (the PNG on disk is not changed), and a caption in plain units."""
    img = Image.open(png).convert("RGB")
    p = (image_event or {}).get("params", {})
    fov = data.field_of_view(image_event)
    parts = []
    if fov:
        _, px, text = data.scale_bar(fov, img.width)
        d = ImageDraw.Draw(img)
        font, text = label_font(max(img.width // 32, 12), text)
        tw = d.textlength(text, font=font)
        h, pad = max(img.height // 80, 3), 6
        x0, y0 = pad + 4, img.height - pad - 4 - h
        top = y0 - font.size - 4
        d.rectangle([x0 - pad, top - pad, x0 + max(px, tw) + pad, y0 + h + pad], fill=(0, 0, 0))
        d.rectangle([x0, y0, x0 + px, y0 + h], fill=(255, 255, 255))
        d.text((x0, top), text, fill=(255, 255, 255), font=font)
        parts += [f"field of view {data.format_value(fov)} wide", f"magnification ×{p['mag']:,.0f}"]
    if isinstance(p.get("focus"), (int, float)):
        parts.append(f"focus (working distance) {data.format_value(p['focus'])}")
    return img, " · ".join(parts) or "frame"


def activity_feed(events: list[dict], n: int = 8) -> None:
    steps = data.activity(events)
    if not steps:
        st.markdown("No steps yet: the run is starting.")
        return

    def line(s: dict) -> str:
        conf = "" if s["confidence"] is None else f" · confidence {s['confidence']:.2f}"
        return f"**{data.STAGE_INFO[s['module']][0]}** · {s['t']:.1f} s{conf}  \n{s['text']}"

    for s in steps[-n:]:
        st.markdown(line(s))
    if len(steps) > n:
        with st.expander(f"all {len(steps)} steps"):
            for s in steps:
                st.markdown(line(s))


def counters(s) -> None:
    led = s.ledger
    hits = led.get("touch_alarms", 0)
    st.markdown(
        f"So far: {led.get('requests', 0)} microscope commands, {led.get('writes', 0)} of 180 allowed settings "
        f"changes, {led.get('images', 0)} images, electron dose {data.format_sci(s.dose_C, 'C')}, "
        + ("no stage collisions." if not hits else f"**{hits} stage collision{'s' * (hits > 1)}** (−50 points each)."),
        help=" ".join(data.GLOSSARY[k] for k in ("Settings changed", "Electron dose", "Stage collision")))


def technical_details(events: list[dict], s) -> None:
    with st.expander("Technical details (for developers)"):
        st.markdown("**Each module's last judgement**")
        for mod, m in s.modules.items():
            conf = m["confidence"]
            st.markdown(f"**{mod}** · `{m['action']}`  \n{m['why'] or '-'}")
            if conf is not None:
                st.progress(min(max(float(conf), 0.0), 1.0), text=f"confidence {conf:.2f}")
        st.markdown("**Microscope settings (cumulative, SI units)**")
        st.json(s.controls, expanded=False)
        st.markdown("**Raw trace events (newest first)**")
        st.dataframe([{k: e.get(k) for k in ("seq", "t", "module", "action", "confidence", "why")} | {
            "params": str(e.get("params"))[:120]} for e in s.recent], use_container_width=True, hide_index=True)
        st.caption(f"trace file: {path}")


def render(events: list[dict], scrub: bool) -> None:
    """scrub=True: replay with an event slider; False: follow the newest event."""
    challenge_id = data.challenge_of(path.parent.name)
    briefing_card(challenge_id)
    i = st.slider("replay: drag to step through the run", 0, len(events) - 1, len(events) - 1) \
        if scrub and len(events) > 1 else len(events) - 1
    shown = events[: i + 1]
    stage_bar(shown)
    answer_and_clock(shown, challenge_id)

    s = state_at(events, i, path.parent)
    if s.pending_approval:
        st.warning(f"Waiting for human approval: {s.pending_approval.get('why')}  {s.pending_approval.get('params')}")
    if s.alarms:
        st.error(f"{len(s.alarms)} problem(s) during the run, last: {s.alarms[-1]['action']} · "
                 f"{s.alarms[-1].get('why') or s.alarms[-1].get('params')}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Microscope image")
        if s.image and s.image.exists():
            img, caption = frame_with_scale_bar(s.image, s.image_event)
            st.image(img, caption=caption, use_container_width=True)
        else:
            st.info("No image yet: the microscope has not taken a frame in this run.")
    with right:
        st.subheader("Steps so far")
        activity_feed(shown)
    confidence_chart(shown)
    counters(s)
    technical_details(events, s)


# ---- History view --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def summary(p: Path, mtime: float, launch_mtime: float) -> dict:
    return data.run_summary(p)  # mtimes are only cache keys: a trace still being written is re-read


def mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def sample_tests(rows: list[dict]) -> None:
    tests = data.batch_summary(rows)
    st.subheader("Tests on several samples")
    if not tests:
        st.markdown("None yet. Press **Test on 4 samples** in the sidebar to run one measurement on 4 sample "
                    "versions.")
        return
    st.markdown("Each seed is a different sample with a different true size, so the answers are expected to "
                "differ. What matters is each answer's error against its own sample's true value: **bias** is "
                "the mean error, **±2σ** the spread of the errors, both in % of the true value.")
    tdf = pd.DataFrame([{
        "challenge": t["challenge"], "verdict": t["verdict"], "within tolerance": t["passed"],
        "bias %": data.pct_text(t["bias_pct"]), "±2σ %": data.pct_text(t["two_sigma_pct"], signed=False), "tolerance %": t["tolerance_pct"],
        "answers": ", ".join(t["answers"]), "seeds": ", ".join(str(x) for x in t["seeds"]),
        "started": t["batch"]} for t in tests])
    st.dataframe(tdf, hide_index=True, use_container_width=True,
                 column_config={"bias %": st.column_config.TextColumn(alignment="right"),
                                "±2σ %": st.column_config.TextColumn(alignment="right"),
                                "tolerance %": st.column_config.NumberColumn(format="± %g")})
    checked = [t for t in tests if t["errors_pct"]]
    if not checked:
        return
    pick = st.selectbox("Show errors of test", range(len(checked)),
                        format_func=lambda k: f"{checked[k]['batch']} · {checked[k]['challenge']}")
    t = checked[pick]
    tol = t["tolerance_pct"] or 0.0
    pts = pd.DataFrame({"seed": [str(x) for x in t["seeds"]], "error %": t["errors_pct"]})
    band = alt.Chart(pd.DataFrame({"lo": [-tol], "hi": [tol]})).mark_rect(opacity=0.15, color="#2ca02c").encode(
        y="lo:Q", y2="hi:Q")
    dots = alt.Chart(pts).mark_circle(size=120).encode(
        x=alt.X("seed:N", title="sample version (seed)"), y=alt.Y("error %:Q", title="error vs true value [%]"),
        tooltip=["seed", "error %"])
    st.altair_chart((band + dots).properties(height=260, title="Error per sample (green band: within tolerance)"),
                    use_container_width=True)


def history_view() -> None:
    rows = [summary(p, mtime(p), mtime(p.parent / data.LAUNCH_FILE)) for p in traces if data.is_run(p)]
    if not rows:
        st.info("No runs yet. Press **Start run** in the sidebar; each run you start is listed here.")
        return
    sample_tests(rows)
    st.subheader("All runs")
    cols = ["challenge", "answer", "error_pct", "pass", "confidence", "seed", "source", "mode", "time_s",
            "status", "run"]
    df = pd.DataFrame(rows)[cols]
    df["seed"] = df["seed"].astype("Int64")  # blank, not "None", where unknown
    for c in ("confidence", "time_s"):
        df[c] = pd.to_numeric(df[c])
    df["error_pct"] = df["error_pct"].map(data.pct_text)  # blank until the trace records the true value
    df[["source", "mode"]] = df[["source", "mode"]].fillna("")
    df["pass"] = df["pass"].map({True: "pass", False: "fail"}).fillna("")  # blank = truth unknown, not a fail
    st.markdown("Click a row to replay that run.")
    st.caption("Seed, microscope and driver are known for runs started from this page. Error % needs the true "
                "value in the run, which is not recorded yet.")

    def open_selected() -> None:
        sel = ss["history_table"].selection.rows
        if sel:
            ss.next_trace, ss.next_live, ss.next_view = rows[sel[0]]["path"], False, "Run"

    st.dataframe(df, key="history_table", on_select=open_selected, selection_mode="single-row",
                 hide_index=True, use_container_width=True,
                 column_config={"confidence": st.column_config.NumberColumn(format="%.2f"),
                                "time_s": st.column_config.NumberColumn("time [s]", format="%.1f"),
                                "error_pct": st.column_config.TextColumn("error %", alignment="right")})


if view == "Learn":
    pass  # drawn above, before the run list was needed
elif view == "History":
    history_view()
elif live:
    @st.fragment(run_every=LIVE_REFRESH_S)
    def follow() -> None:
        events = load(path)
        if events:
            render(events, scrub=False)
        else:
            st.info("waiting for the first event…")

    follow()
else:
    events = load(path)
    if not events:
        st.info("This run has no events yet: it may still be starting. Turn on **Live** to follow it.")
        st.stop()
    render(events, scrub=True)
