"""Block `feedback`: turns an evaluation into what Claude reads (numbers per seed, ground truth before/after, error,
compact AutoScript trace, thumbnails) and raises warnings for the human expert."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from . import bus, diagnose
from .tasks import TASKS


def flags(ev: dict) -> list[str]:
    out = []
    for r in ev.get("runs", []):
        frames = sum(v for k, v in r.get("trace", {}).get("calls", {}).items() if "acquire" in k)
        if r.get("ok") and frames == 0:
            out.append("seed %s succeeded without any frame: suspicious" % r["seed"])
        res = r.get("result") if isinstance(r.get("result"), dict) else {}
        if not r.get("error") and "state" not in res:
            out.append("seed %s: the skill returned no 'state' (step 1, survey(), missing)" % r["seed"])
        if r.get("seconds", 0) > 150:
            out.append("seed %s took %.0f s (score halves at 300 s)" % (r["seed"], r["seconds"]))
    return out


TOLERANCE = {   # check() detail -> fraction of the success tolerance used (1.0 = at the limit, >1 = failed)
    "tem_autofocus": lambda c: abs(c["defocus_nm"]) / 50.0,
    "eucentric_height": lambda c: abs(c["end_um"]) / 0.5,
    "center_c2_aperture": lambda c: c["end"] / 0.01,
    "find_particles": lambda c: (1.0 - c["f1"]) / 0.4,
    "raster_count": lambda c: c["relative_error"] / 0.15,
}


def error_frac(r: dict, task: str):
    """Fraction of the tolerance this seed used, from the bench's check() details; None if unknown."""
    c = r.get("check") or {}
    if "error_frac" in c:                                     # fake twin
        return c["error_frac"]
    try:
        return float(TOLERANCE[task](c))
    except (KeyError, TypeError, ValueError):
        return None


def worst(ev: dict, task: str):
    """(worst error fraction, its seed) over the runs; (None, None) if no run reports one."""
    es = [(e, r["seed"]) for r in ev.get("runs", []) if (e := error_frac(r, task)) is not None]
    return max(es) if es else (None, None)


def margin_text(ev: dict, task: str) -> str:
    return ", ".join("seed %s %s" % (r["seed"], "?" if (e := error_frac(r, task)) is None else "%.0f%%" % (100 * e))
                     for r in ev.get("runs", []))


def digest(ev: dict, task: str) -> dict:
    """Short form sent to the orchestrator (and shown on the dashboard)."""
    f = flags(ev)
    d = {"success_rate": ev["success_rate"], "mean_seconds": round(ev["mean_seconds"], 1),
         "score": round(ev["score"], 3), "worst_error_frac": worst(ev, task)[0], "warnings": f}
    bus.emit("feedback", "orchestrator", "feedback", **d)
    return d


def _fmt(v):
    if isinstance(v, bool):
        return "y" if v else "n"
    if isinstance(v, float):
        return "%.3g" % v
    if v is None:
        return "-"
    return str(v)[:14]


def frames_table(r: dict, task: str, max_rows: int = 14) -> str:
    """One line per frame the skill acquired: what it had set, the ground truth, the task's image metrics."""
    fr = r.get("frames") or []
    if not fr:
        return ""
    if len(fr) > max_rows:
        fr = fr[:3] + fr[-(max_rows - 3):]
    skeys = sorted({k for f in fr for k in f["state"]})
    tkeys = TASKS[task]["truth_keys"]
    mkeys = [k for k in TASKS[task]["frame_keys"] if any(k in f["m"] for f in fr)]
    short = lambda k: k.split(".")[-1] if "move" not in k else "stage"
    head = ["#", "t_s"] + [short(k) for k in skeys] + ["TRUE " + k for k in tkeys] + mkeys
    lines = [" | ".join(head)]
    for f in fr:
        lines.append(" | ".join([str(f["frame"]), _fmt(f["t_s"])] + [_fmt(f["state"].get(k)) for k in skeys]
                                + [_fmt(f["truth"].get(k)) for k in tkeys] + [_fmt(f["m"].get(k)) for k in mkeys]))
    return ("frames (%d acquired; state = what the skill had set, TRUE = twin ground truth, metrics = skillkit):\n"
            % r.get("n_frames", len(r["frames"]))) + "\n".join(lines)


def text(ev: dict, task: str) -> str:
    if ev.get("fatal"):
        return "Evaluation failed before scoring: %s" % ev["fatal"]
    keys = TASKS[task]["truth_keys"]
    pick = lambda d: {k: d.get(k) for k in keys if isinstance(d, dict) and k in d}
    lines = ["Seeds %s: success %.0f%%, mean %.1f s, score %.3f, twin time %.0f s."
             % (ev["seeds"], 100 * ev["success_rate"], ev["mean_seconds"], ev["score"], ev["twin_seconds"])]
    for r in ev["runs"]:
        e = error_frac(r, task)
        lines += ["\n## seed %s: %s in %.1f s%s" % (r["seed"], "OK" if r["ok"] else "FAIL", r["seconds"],
                                                  "" if e is None else ", %.0f%% of the tolerance used" % (100 * e)),
                  "check: %s" % json.dumps(r["check"], default=float)]
        if keys:
            lines.append("ground truth before: %s | after: %s" % (json.dumps(pick(r["truth_before"]), default=float),
                                                                json.dumps(pick(r["truth_after"]), default=float)))
        res = r["result"] if isinstance(r.get("result"), dict) else {}
        if res.get("state"):
            st = res["state"]
            lines.append("step 1, state the skill extracted: %s" % json.dumps(
                {k: st[k] for k in st if k in ("flags", "lit_frac", "centre_dx", "centre_dy", "centre_off", "contrast",
                                               "n_particles", "diam_px_median", "intensity", "defocus_um", "mag",
                                               "beam_shift", "stage_um", "frame_error")}, default=float)[:600])
        if res.get("decisions"):
            lines.append("step 2, decisions it made: %s" % json.dumps(res["decisions"], default=float)[:500])
        rest = {k: v for k, v in res.items() if k not in ("state", "decisions")} if res else r["result"]
        lines.append("params: %s | returned: %s" % (json.dumps(r["params"], default=float),
                                                   json.dumps(rest, default=float)[:400]))
        if r.get("error"):
            lines.append("exception:\n%s" % r["error"][-1500:])
        tab = frames_table(r, task)
        if tab:
            lines.append(tab)
        tr = r.get("trace", {})
        lines.append("AutoScript usage: %s" % json.dumps(tr.get("calls", {})))
        lines.append("seconds by call: %s" % json.dumps(tr.get("seconds_by_call", {})))
    f = flags(ev)
    if f:
        lines.append("\nwarnings: " + "; ".join(f))
    dg = diagnose.text(ev, task)                       # factory-only: which hidden quantity drives the error
    if dg:
        lines.append(dg)
    return "\n".join(lines)


def images(ev: dict, n: int) -> list:
    runs = sorted(ev.get("runs", []), key=lambda r: r["ok"])          # failing seeds first
    paths = [p for r in runs for p in r.get("thumbnails", [])[-1:]][:n]
    out = []
    for p in paths:
        out += [{"type": "text", "text": "last frame of %s:" % Path(p).name},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(Path(p).read_bytes()).decode()}}]
    return out
