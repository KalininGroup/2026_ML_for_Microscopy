"""Trace -> dashboard state. Pure functions (no Streamlit) so they are testable offline.

The dashboard reads ONLY trace.jsonl files (schema in microscopy/trace.py), plus the small launch.json it
writes itself next to a run it started (seed / source / mode are not in the trace).
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlencode

from microscopy import challenges, config, trace
from microscopy.imaging import geometry

EXAMPLE = Path(__file__).with_name("example") / "trace.jsonl"
STAGE_MODULES = ("align", "locate", "measure", "orchestrator", "agent")


def list_traces(runs_dir: Path = config.RUNS_DIR) -> list[Path]:
    """Experiment runs newest first, then benchmark (harness) cases newest first, the shipped example last.

    Runs come first so the page opens on an experiment, not on one of the 128 cases a harness run writes.
    """
    found = sorted(runs_dir.glob("**/trace.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    found = [p for p in found if is_run(p, runs_dir)] + [p for p in found if not is_run(p, runs_dir)]
    return [*found, EXAMPLE] if EXAMPLE.exists() else found


def load(path: Path) -> list[dict]:
    return trace.load(path)


@dataclass
class State:
    seq: int
    image: Path | None = None  # absolute path of the latest frame at or before seq
    image_event: dict | None = None
    controls: dict = field(default_factory=dict)  # cumulative from `set` events
    ledger: dict = field(default_factory=dict)
    dose_C: float = 0.0
    t: float = 0.0
    modules: dict = field(default_factory=dict)  # module -> {"why", "confidence", "action", "seq"}
    answer: dict | None = None  # latest proposed answer
    pending_approval: dict | None = None  # agent/human-in-the-loop request not yet answered
    alarms: list[dict] = field(default_factory=list)
    recent: list[dict] = field(default_factory=list)


def state_at(events: list[dict], i: int, run_dir: Path, recent: int = 15) -> State:
    """Dashboard state after event index i (inclusive)."""
    i = max(min(i, len(events) - 1), 0)
    st = State(seq=i)
    for ev in events[: i + 1]:
        if ev.get("image"):
            st.image, st.image_event = run_dir / ev["image"], ev
        if ev["module"] == "instrument" and ev["action"] == "set":
            st.controls.update(ev["params"])
        if ev.get("ledger"):
            st.ledger = ev["ledger"]
        st.dose_C, st.t = ev.get("dose_C", st.dose_C), ev.get("t", st.t)
        if ev["module"] in STAGE_MODULES and (ev.get("why") or ev.get("confidence") is not None):
            st.modules[ev["module"]] = {"why": ev.get("why", ""), "confidence": ev.get("confidence"),
                                        "action": ev["action"], "seq": ev["seq"]}
        ans = ev["params"].get("answer") if isinstance(ev.get("params"), dict) else None
        if ans and ev["module"] in ("measure", "orchestrator", "agent"):
            st.answer = ans
        if ev["action"] == "approval_request":
            st.pending_approval = ev
        elif ev["action"] in ("approval", "approval_timeout"):
            st.pending_approval = None
        if ev["action"] in ("TOUCH_ALARM", "error", "llm_error"):
            st.alarms.append(ev)
    st.recent = events[max(0, i + 1 - recent) : i + 1][::-1]
    return st


# ---------------------------------------------------------------------------------------------------------
# Experimenter front end: launching a run, reading it in plain units, run history. Still pure (no Streamlit).

SOURCES = ("fake", "sandbox")  # what the Run panel offers. Never "live": see orchestrator_cmd.
MODES = ("scripted", "agent")
PIPELINE = ("align", "locate", "measure")  # the scripted stages, in order
# Flags that start a SCORED challenge (one attempt, no restart). The dashboard must never pass them.
FORBIDDEN_FLAGS = frozenset({"--live", "--i-mean-it"})
LAUNCH_FILE = "launch.json"  # written by the dashboard next to a trace it started: seed / source / mode

_RUN_ID = re.compile(r"^\d{8}-\d{6}-(?P<challenge>.+?)(?P<live>-LIVE)?$")


def orchestrator_cmd(challenge: str, seed: int, source: str, mode: str, python: str = sys.executable) -> list[str]:
    """The dry-run orchestrator command for the Run button. Refuses anything that could start a scored run."""
    if challenge not in challenges.challenge_ids():
        raise ValueError(f"unknown challenge {challenge!r}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {source!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    cmd = [python, "-m", "microscopy.orchestrator", "--challenge", challenge, "--seed", str(int(seed)),
           "--source", source, "--mode", mode]
    if FORBIDDEN_FLAGS & set(cmd):  # unreachable with the checks above; kept so a later edit can't slip one in
        raise ValueError("the dashboard never starts a scored run")
    return cmd


def run_blocked(source: str, own_run_going: bool, sandbox_run_going: bool) -> str | None:
    """Why the Run button is disabled, or None. One sandbox per person: a second run would close the first."""
    if own_run_going:
        return "a run you started is still going"
    if source == "sandbox" and sandbox_run_going:
        return "a sandbox run is in progress (one sandbox per person)"
    return None


def challenge_of(run_id: str) -> str | None:
    """'20261217-165910-um-asic-pad' -> 'um-asic-pad' (None if the name is not an orchestrator run dir)."""
    m = _RUN_ID.match(run_id)
    if m and m["challenge"] in challenges.challenge_ids():
        return m["challenge"]
    return None


def find_new_trace(challenge: str, before: set[Path], since: float,
                   runs_dir: Path = config.RUNS_DIR) -> Path | None:
    """Newest trace for `challenge` that did not exist in `before` and was written at or after `since`."""
    new = [p for p in runs_dir.glob("*/trace.jsonl")
           if p not in before and challenge_of(p.parent.name) == challenge and p.stat().st_mtime >= since]
    return max(new, key=lambda p: p.stat().st_mtime, default=None)


def write_launch(run_dir: Path, **meta) -> None:
    (run_dir / LAUNCH_FILE).write_text(json.dumps(meta, indent=1))


def read_launch(run_dir: Path) -> dict:
    with contextlib.suppress(OSError, json.JSONDecodeError):
        return json.loads((run_dir / LAUNCH_FILE).read_text())
    return {}


_SCALES = ((1e-3, "mm"), (1e-6, "µm"), (1e-9, "nm"))


def display_unit(value: float, unit: str = "m") -> tuple[str, float]:
    """(label, metres per label) that suits `value`: 4.1e-5 m -> ('µm', 1e-6). Dimensionless -> ('no unit', 1)."""
    if unit != "m":
        return "no unit", 1.0
    return next(((name, sc) for sc, name in _SCALES if abs(value) >= sc), ("nm", 1e-9))


def format_value(value, unit: str = "m") -> str:
    """SI -> what an experimenter reads: 4.123e-7 m -> '412.3 nm'. Dimensionless (unit '1') stays a number."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "–"
    if unit != "m":
        return f"{value:.4g}"
    name, scale = display_unit(value)
    return f"{value / scale:.4g} {name}"


def timeline(events: list[dict]) -> list[tuple[float, str, float]]:
    """(t [s], module, confidence) for every judgement a pipeline module made, in trace order."""
    return [(float(e.get("t", 0.0)), e["module"], float(e["confidence"])) for e in events
            if e.get("module") in STAGE_MODULES and e.get("confidence") is not None]


@dataclass
class Progress:
    stages: tuple[str, ...]  # what to draw, in order; the last one is always "submit"
    done: tuple[str, ...]
    current: str | None  # None before anything happened
    dry_run: bool | None = None  # from the orchestrator decision; None until it decides
    submitted: bool = False  # True only if the instrument logged a real SUBMIT


def stage_progress(events: list[dict]) -> Progress:
    """Where the run is: align -> locate -> measure -> submit (agent runs: agent -> submit)."""
    agent = any(e.get("module") == "agent" for e in events)
    stages = ("agent", "submit") if agent else (*PIPELINE, "submit")
    done = {e["module"] for e in events if e.get("action") == "stage"}
    decision = next((e for e in reversed(events) if e.get("module") == "orchestrator"
                     and e.get("action") == "decision"), None)
    submitted = any(e.get("action") == "SUBMIT" for e in events)
    if decision is not None:
        done |= set(stages[:-1])
    if decision is not None or submitted:
        done.add("submit")
    current = next((s for s in stages if s not in done), None) if events else None
    if current is None and events:
        current = "submit"
    return Progress(stages, tuple(s for s in stages if s in done), current,
                    None if decision is None else bool(decision["params"].get("dry_run", True)), submitted)


def final_answer(events: list[dict]) -> tuple[float | None, float | None]:
    """(value, confidence): the orchestrator's decision if it made one, else the latest proposed answer."""
    for want in (("orchestrator",), ("measure", "agent")):
        for e in reversed(events):
            ans = e.get("params", {}).get("answer") if isinstance(e.get("params"), dict) else None
            if e.get("module") in want and isinstance(ans, dict) and "value" in ans:
                return ans["value"], e.get("confidence")
    return None, None


def truth_of(events: list[dict]) -> float | None:
    """Ground truth, if the run recorded it (fake runs only) as params.truth = value or {"value": value}.

    The orchestrator does not record it yet; this is the format proposed to its owner.
    """
    for e in events:
        tr = e.get("params", {}).get("truth") if isinstance(e.get("params"), dict) else None
        if isinstance(tr, dict):
            tr = tr.get("value")
        if isinstance(tr, (int, float)) and math.isfinite(tr) and tr != 0:
            return float(tr)
    return None


def rel_error(value: float | None, truth: float | None) -> float | None:
    if value is None or truth is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return (value - truth) / truth


def elapsed(events: list[dict]) -> float:
    """Seconds the run has used so far (instrument clock if logged, else trace time)."""
    for e in reversed(events):
        if e.get("ledger", {}).get("elapsed_s") is not None:
            return max(float(e["ledger"]["elapsed_s"]), float(e.get("t", 0.0)))
    return float(events[-1].get("t", 0.0)) if events else 0.0


def run_summary(path: Path) -> dict:
    """One History row for a trace."""
    events = load(path)
    run_dir = path.parent
    challenge = challenge_of(run_dir.name)
    meta = read_launch(run_dir)
    sp = challenges.spec(challenge) if challenge else None
    value, conf = final_answer(events)
    err = rel_error(value, truth_of(events))
    prog = stage_progress(events)
    return {
        "run": run_dir.name, "path": path, "challenge": challenge or "?",
        "seed": meta.get("seed"), "source": "LIVE" if run_dir.name.endswith("-LIVE") else meta.get("source"),
        "mode": meta.get("mode") or ("agent" if "agent" in prog.stages else "scripted" if events else None),
        "answer": format_value(value, sp.unit if sp else "m"), "value_si": value, "confidence": conf,
        "time_s": round(elapsed(events), 1) if events else None,
        "error_pct": None if err is None else round(100 * err, 3),
        "pass": None if err is None or sp is None else abs(err) <= sp.tolerance,
        "status": "done" if "submit" in prog.done else "incomplete",
        "batch": meta.get("batch"),  # id of a test on several samples, for runs started as one
    }


def is_run(path: Path, runs_dir: Path = config.RUNS_DIR) -> bool:
    """An orchestrator run (runs/<stamp>-<challenge>/trace.jsonl), not a harness case or the example."""
    return path.parent.parent == runs_dir and challenge_of(path.parent.name) is not None


def history(runs_dir: Path = config.RUNS_DIR) -> list[dict]:
    """One row per orchestrator run in runs_dir, newest first."""
    return [run_summary(p) for p in list_traces(runs_dir) if is_run(p, runs_dir)]


# ---- dark mode: Streamlit picks its theme when the page loads (?embed_options=dark_theme | light_theme), so the
# toggle reloads the page and carries the open trace and view through the reload in the URL.

def trace_key(path: Path, runs_dir: Path = config.RUNS_DIR) -> str:
    """Short, URL-safe id of a trace: its run dir relative to runs/, or 'example'."""
    if path == EXAMPLE:
        return "example"
    try:
        return path.parent.relative_to(runs_dir).as_posix()
    except ValueError:
        return path.parent.name


def trace_from_key(key: str | None, traces: list[Path], runs_dir: Path = config.RUNS_DIR) -> Path | None:
    return next((p for p in traces if key is not None and trace_key(p, runs_dir) == key), None)


def theme_query(dark: bool, trace: str | None = None, view: str | None = None) -> str:
    """Query string that reloads the page in the chosen theme, on the same trace and view."""
    params = {"embed_options": "dark_theme" if dark else "light_theme"}
    if trace:
        params["trace"] = trace
    if view:
        params["view"] = view
    return "?" + urlencode(params)


# ---- plain language: for experimenters who have not seen the code -------------------------------------

STAGE_INFO = {
    "align": ("Align the microscope", "Straighten the electron beam (gun, aperture, stigmator) so images are sharp."),
    "locate": ("Find the feature", "Map the sample at low magnification, recognise the target and focus on it."),
    "measure": ("Measure", "Zoom in, find the feature's edges and turn pixels into metres."),
    "agent": ("AI agent at work", "Claude chooses the next microscope action itself, using the same tools."),
    "submit": ("Answer", "In a dry run the answer is shown here and never sent to the competition."),
    "orchestrator": ("Decision", "Checks the answer is valid and decides what would be submitted."),
}

GLOSSARY = {
    "Challenge": "One of the 16 competition tasks: a feature on a virtual sample to measure (a width, pitch, "
                 "diameter ...).",
    "Seed": "Picks one version of the virtual sample and of the starting misalignment. Different seeds are "
            "different samples: the feature's true size changes too. The same seed always gives the same "
            "starting point, so a run can be repeated exactly.",
    "Fake / sandbox": "fake: a synthetic microscope on this computer, instant, no key needed. sandbox: your own "
                      "copy of the competition's virtual SEM over the internet (needs a key). Neither is scored.",
    "Scripted / agent": "scripted: fixed steps align → locate → measure. agent: Claude decides each step "
                        "(needs an Anthropic API key).",
    "Dry run": "The agent works out an answer but never submits it. This page only starts dry runs.",
    "Tolerance": "How close to the true value an answer must be to count, e.g. ±1 %. Outside it scores zero.",
    "Confidence": "The agent's own estimate (0 to 1) that its answer is within tolerance. A self-assessment, "
                  "not a check against the truth.",
    "Field of view": "Width of the area shown in the image. Higher magnification = smaller field of view.",
    "Magnification": "Here defined as 127 mm divided by the field of view (the competition's convention).",
    "Focus (working distance)": "Distance at which the beam is focused. Sharp images need it at the sample "
                                "surface.",
    "Stigmation": "Correction of an elliptical (astigmatic) beam, which smears edges in one direction.",
    "Electron dose": "Total charge the beam has put on the sample, in coulombs. Less is better: dose costs points "
                     "and can damage real samples.",
    "Settings changed": "Number of microscope settings the agent changed. A run may change at most 180.",
    "Stage collision": "The sample stage came too close to the lens (a touch alarm): −50 points each.",
    "Test on several samples": "The same measurement on several seeds (sample versions). Each answer is "
                               "compared with that sample's true value: bias is the mean error, ±2σ the "
                               "spread of the errors. The answers themselves differ because the samples do.",
    "Holdout seed": "Seeds divisible by 5 are kept aside for the final evaluation; tests skip them so we don't "
                    "tune the method on them.",
}

_UM = re.compile(r"(\d)\s?um\b")
# Panel meters the align module names in its messages, in words (see align/column.py).
_METERS = {"wobble_px": "beam wobble (aperture alignment)", "stig_shift_px": "stigmator-centre shift",
           "gun_transmission": "beam current"}


def plain(text: str) -> str:
    """Small fixes so module messages read well: '295 um' -> '295 µm', meter names in words."""
    text = _UM.sub(r"\1 µm", text or "")
    for name, words in _METERS.items():
        text = text.replace(name, words)
    return text


def activity(events: list[dict]) -> list[dict]:
    """The run as a story: each pipeline message once, in order, with the stage it belongs to."""
    out: list[dict] = []
    for e in events:
        why = plain(e.get("why", "")).strip()
        if e.get("module") not in STAGE_INFO or not why:
            continue
        if out and out[-1]["text"] == why:  # `result` and `stage` repeat the same line
            continue
        out.append({"t": float(e.get("t", 0.0)), "module": e["module"], "text": why,
                    "confidence": e.get("confidence")})
    return out


def confidence_words(c: float | None) -> str:
    if c is None:
        return "not stated"
    # "high" = sure enough that the pipeline stops refining (config.SUBMIT_CONFIDENCE)
    return "high" if c >= config.SUBMIT_CONFIDENCE else "medium" if c >= 0.5 else "low"


def field_of_view(image_event: dict | None) -> float | None:
    """Width of the frame in metres, from the magnification logged with it."""
    mag = (image_event or {}).get("params", {}).get("mag")
    if not isinstance(mag, (int, float)) or mag <= 0:
        return None
    return geometry.pixel_size({"mag": mag}) * geometry.IMAGE_W


def scale_bar(fov_m: float, width_px: int, frac: float = 0.2) -> tuple[float, int, str]:
    """A round scale-bar length (1, 2 or 5 x 10^k m) near `frac` of the frame: (metres, pixels, label)."""
    target = fov_m * frac
    k = math.floor(math.log10(target))
    length = max(m * 10.0**k for m in (1, 2, 5) if m * 10.0**k <= target)
    return length, round(length / fov_m * width_px), format_value(length)


def trace_label(path: Path, runs_dir: Path = config.RUNS_DIR) -> str:
    """'17 Dec 17:05:28 · um-lens-diameter' instead of a directory name."""
    if path == EXAMPLE:
        return "example run (shipped with the dashboard)"
    name = path.parent.name
    if is_run(path, runs_dir):
        m = _RUN_ID.match(name)
        stamp = time.strptime(name[:15], "%Y%m%d-%H%M%S")
        return f"{time.strftime('%d %b %H:%M:%S', stamp)} · {m['challenge']}{' · LIVE' if m['live'] else ''}"
    return f"benchmark · {trace_key(path, runs_dir)}"


def test_seeds(start: int, n: int = 4) -> list[int]:
    """n seeds from `start` on, skipping holdout seeds (seed % 5 == 0)."""
    seeds, s = [], max(int(start), 1)
    while len(seeds) < n:
        if s % config.HOLDOUT_MODULUS:
            seeds.append(s)
        s += 1
    return seeds


def batch_summary(rows: list[dict]) -> list[dict]:
    """One row per test on several samples (runs sharing a `batch`).

    Each seed is a different sample with a different true size, so the answers themselves are expected to
    differ: only their errors against each sample's true value say how well the method works. Bias = mean
    error (trueness), ±2σ = spread of the errors (precision), both in % of the true value.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("batch"):
            groups.setdefault(r["batch"], []).append(r)
    out = []
    for batch, rs in groups.items():
        rs = sorted(rs, key=lambda r: (r["seed"] is None, r["seed"]))
        cid = rs[0]["challenge"]
        sp = challenges.spec(cid) if cid in challenges.challenge_ids() else None
        answered = [r for r in rs if isinstance(r["value_si"], (int, float)) and math.isfinite(r["value_si"])]
        errs = [r["error_pct"] for r in answered if r.get("error_pct") is not None]
        checked = len(errs) == len(answered) and bool(errs)
        bias = sum(errs) / len(errs) if checked else None
        two_sigma = (2 * (sum((e - bias) ** 2 for e in errs) / (len(errs) - 1)) ** 0.5
                     if checked and len(errs) > 1 else None)
        passed = sum(1 for r in answered if r["pass"]) if checked else None
        if not answered:
            verdict = "no answers yet"
        elif not checked:
            verdict = "can't be checked: the true values are not recorded in these runs yet"
        elif passed == len(answered):
            verdict = "all within tolerance"
        else:
            verdict = f"{passed} of {len(answered)} within tolerance"
        out.append({
            "batch": batch, "challenge": cid, "source": rs[0]["source"], "mode": rs[0]["mode"],
            "seeds": [r["seed"] for r in answered], "answers": [r["answer"] for r in answered],
            "errors_pct": errs if checked else None, "n": len(answered),
            "bias_pct": None if bias is None else round(bias, 2),
            "two_sigma_pct": None if two_sigma is None else round(two_sigma, 2),
            "tolerance_pct": None if sp is None else 100 * sp.tolerance,
            "passed": "" if passed is None else f"{passed} / {len(answered)}", "verdict": verdict,
        })
    return sorted(out, key=lambda b: b["batch"], reverse=True)


# ---- visual system (see DESIGN.md): one accent, data colours that read on both themes -------------------

ACCENT = "#2f6fc0"  # primary action, focus, current step. Same value in .streamlit/config.toml.
# Step colours for charts: relative luminance 0.10-0.30, so each clears 3:1 on the light (#ffffff) and the dark
# (#171614) background. Each step also gets its own marker shape, so colour is never the only cue.
STEP_STYLE = {
    "align": ("#b8620b", "circle"),
    "locate": ("#2e7d4f", "square"),
    "measure": ("#b0406e", "triangle-up"),
    "agent": ("#2e7d4f", "square"),  # only in agent runs, which have no locate step
    "orchestrator": ("#6b6b6b", "diamond"),
}
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def pct_text(value: float | None, signed: bool = True) -> str:
    """A % for a table cell: "+1.19", "3.53", or blank when not known (Streamlit would write "None")."""
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def format_sci(value: float, unit: str = "") -> str:
    """2.16e-10 -> '2.16 × 10⁻¹⁰ C': scientific notation as a person writes it."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "not known"
    if value == 0:
        return f"0 {unit}".strip()
    exp = math.floor(math.log10(abs(value)))
    mant = value / 10**exp
    if round(abs(mant), 2) >= 10:  # 9.996 rounds up to 10.00
        mant, exp = mant / 10, exp + 1
    return f"{mant:.3g} × 10{str(exp).translate(_SUPERSCRIPT)} {unit}".strip()


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 2 contrast ratio of two #rrggbb colours."""
    def lum(h: str) -> float:
        c = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)
