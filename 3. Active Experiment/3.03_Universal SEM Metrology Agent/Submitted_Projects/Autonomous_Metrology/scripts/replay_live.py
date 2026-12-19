"""Replay recorded live frames through the CURRENT measure code and score the readings against the known labels.

    uv run python scripts/replay_live.py --root runs/live-traces/live-2026-12-17                # agent tool frames
    uv run python scripts/replay_live.py --root <dir> --stage-frames                              # + scripted-stage frames
    uv run python scripts/replay_live.py --root <dir> --all-frames --challenges um-mems-gap       # every frame
    uv run python scripts/replay_live.py --compare runs/replay-before runs/replay-after           # diff two summaries

Offline only: no instrument, no network. For each selected frame it rebuilds the readout dict the agent's
measure_feature got (mag, hfw, pixel, focus, stage x/y/tilt/rot from the trace's acquire and set events), loads the
frame (full-res 16-bit if recorded, else the 8-bit 512 px copy upsampled to 1024x768 and flagged), calls
measure.measure_feature(img, ro, spec, context) and compares with what the trace recorded. Writes results.jsonl
(one row per reading), summary.json and summary.md to --out (default runs/replay-<stamp>). See docs/LIVE_REPLAY.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Run directories inside the root, and whether their runs were scored.
GROUPS = {"runs": "scored", "sandbox_runs": "sandbox", "sandbox_runs_oldmain": "sandbox"}

# ---- labels ------------------------------------------------------------------------------------------------------
# Scored runs, 2026-12-17 (FINDINGS.md "FINAL" table, server_status.json). A correct submission puts the truth within
# tolerance of the submitted value; we use the submitted value as the truth (so "correct" here is approximate: within
# tol of the label, while the real truth is somewhere within tol of it).
SCORED_CORRECT = {"um-mems-pitch": 1.4447e-5, "um-mems-gap": 1.5416e-6, "um-lens-diameter": 4.269275e-4}
# A failed submission: the truth is NOT within tolerance of this value.
SCORED_WRONG = {
    "um-mems-width": 4.822e-6, "um-asic-pad": 4.134e-7, "um-asic-m1-width": 4.979e-7, "um-asic-m2-width": 1.2686e-7,
    "um-asic-m3-width": 3.85e-7, "um-asic-m4-width": 8.05e-7, "um-pic-grating-duty": 0.4677,
    "um-pic-spiral-pitch": 2.08e-5, "um-pic-cladding": 1.7, "um-lens-pillar-diameter": 4.76e-7,
    "um-tilt-height": 4.751e-5,
}
# Sandbox runs used seed 1. Teammate-measured seed-1 truth (outer edge), origin/harness/real-truth:docs/HARNESS_TRUTH.md.
SANDBOX_TRUTH = {"um-mems-width": 3.319e-6, "um-mems-gap": 1.675e-6, "um-lens-pillar-diameter": 2.366e-7,
                 "um-pic-grating-duty": 0.549, "um-pic-grating-pitch": 0.928e-6}


def labels_for(source: str, cid: str) -> dict:
    """{"truth": float | None, "wrong": [float], "label": short description} for one run."""
    if source == "scored":
        if cid in SCORED_CORRECT:
            return {"truth": SCORED_CORRECT[cid], "wrong": [], "label": "scored correct"}
        if cid in SCORED_WRONG:
            return {"truth": None, "wrong": [SCORED_WRONG[cid]], "label": "scored wrong"}
        return {"truth": None, "wrong": [], "label": "none"}
    if cid in SANDBOX_TRUTH:
        return {"truth": SANDBOX_TRUTH[cid], "wrong": [], "label": "seed-1 truth"}
    return {"truth": None, "wrong": [], "label": "none"}


def within(v: float, ref: float, tol: float) -> bool:
    return math.isfinite(v) and abs(v - ref) <= tol * abs(ref)


def verdict(value: float | None, good: bool | None, lab: dict, tol: float) -> str:
    """correct | false_accept | accepted (no truth to check) | missed (rejected but right) | rejected | none."""
    if good is None:
        return "none"
    v = math.nan if value is None else float(value)
    if not good:
        return "missed" if lab["truth"] is not None and within(v, lab["truth"], tol) else "rejected"
    if not math.isfinite(v):
        return "false_accept"
    if lab["truth"] is not None:
        return "correct" if within(v, lab["truth"], tol) else "false_accept"
    if any(within(v, w, tol) for w in lab["wrong"]):
        return "false_accept"
    return "accepted"


# ---- discovery and paths -----------------------------------------------------------------------------------------

def challenge_of(run_name: str) -> str:
    """'20261217-145051-um-mems-gap-LIVE' -> 'um-mems-gap'."""
    name = re.sub(r"^\d{8}-\d{6}-", "", run_name)
    return name.removesuffix("-LIVE")


def discover_runs(root: Path) -> list[dict]:
    runs = []
    for group, source in GROUPS.items():
        d = root / group
        if not d.is_dir():
            continue
        for rd in sorted(d.iterdir()):
            if (rd / "trace.jsonl").exists():
                runs.append({"run": rd.name, "group": group, "source": source, "dir": rd,
                             "challenge": challenge_of(rd.name)})
    return runs


def resolve(root: Path, rel: str) -> Path | None:
    """Map a manifest path ('runs/<run>/frames/00000.png', relative to a teammate's root) onto this root.

    Tried in order: root/rel as given, then <group>/<run>/<rest> for every group (sandbox_runs_oldmain runs are listed
    under sandbox_runs/ in some manifests)."""
    if not rel:
        return None
    p = root / rel
    if p.exists():
        return p
    parts = Path(rel).parts
    for i, part in enumerate(parts[:-1]):
        if part in GROUPS and i + 1 < len(parts):
            rest = Path(*parts[i + 1:])
            for group in GROUPS:
                q = root / group / rest
                if q.exists():
                    return q
    return None


def manifest_coverage(root: Path, runs: list[dict]) -> dict:
    path = root / "dataset" / "manifest.csv"
    if not path.exists():
        return {"manifest": None}
    rows = list(csv.DictReader(path.open()))
    r8 = sum(resolve(root, r.get("frame_8bit", "")) is not None for r in rows)
    listed16 = [r for r in rows if r.get("frame_raw16")]
    r16 = sum(resolve(root, r["frame_raw16"]) is not None for r in listed16)
    in_manifest = {r["run"] for r in rows}
    return {"manifest": str(path), "rows": len(rows), "frame_8bit_resolved": r8, "raw16_listed": len(listed16),
            "raw16_resolved": r16, "runs_in_manifest": len(in_manifest),
            "runs_not_in_manifest": sorted(r["run"] for r in runs if r["run"] not in in_manifest)}


# ---- trace -------------------------------------------------------------------------------------------------------

def load_trace(path: Path) -> list[dict]:
    out = []
    for line in path.open():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a run killed mid-write leaves half a line
    return out


def _schema_limits() -> dict:
    from microscopy.instrument.client import __file__ as client_file

    snap = Path(client_file).with_name("schema_snapshot.json")
    lim = {}
    for c in json.loads(snap.read_text()).get("controls", []):
        if c.get("kind") == "number" and "min" in c and "max" in c:
            lim[c["key"]] = (float(c["min"]), float(c["max"]))
    return lim


def start_controls(cid: str) -> dict:
    """The challenge's start controls from docs/challenges.json (an offline snapshot: a live seed may differ)."""
    from microscopy import challenges

    try:
        return dict((challenges.snapshot()[cid].get("start") or {}).get("controls") or {})
    except KeyError:
        return {}


def apply_set(controls: dict, params: dict, limits: dict) -> None:
    """Apply one instrument.set event. The trace logs the requested value; the server clamps to the schema range
    (live: tilt -0.5 was applied as 0, tilt 0.9 as 0.785), so clamp the same way."""
    for k, v in params.items():
        if k in limits and isinstance(v, (int, float)) and not isinstance(v, bool):
            lo, hi = limits[k]
            v = min(max(float(v), lo), hi)
        controls[k] = v


_NUM = r"(-?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|NaN|Infinity|-Infinity))"


def parse_recorded(why: str) -> dict:
    """The measure_feature tool's output in a trace (JSON of the Measurement, truncated to 200 chars in the trace)."""
    if not why or not why.lstrip().startswith("{"):
        return {"error": (why or "empty")[:120]}
    try:
        d = json.loads(why)
        det = d.get("details") or {}
        return {"value": float(d.get("value")), "value_px": d.get("value_px"), "method": d.get("method"),
                "good": bool(det.get("good", False)), "n_samples": d.get("n_samples"), "spread": d.get("spread"),
                "truncated": False}
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    out: dict = {"truncated": True}
    for key in ("value", "value_px", "n_samples", "spread"):
        m = re.search(rf'"{key}": {_NUM}', why)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r'"method": "([^"]*)"', why)
    out["method"] = m.group(1) if m else None
    m = re.search(r'"good": (true|false)', why)
    if m:
        out["good"] = m.group(1) == "true"
    elif out["method"] == "otsu-runs":  # the generic fallback is always good=false (measure/feature.py)
        out["good"] = False
    else:
        out["good"] = None
    return out


def build_ro(acq: dict, controls: dict) -> dict:
    """The readout dict Instrument.acquire() returns, as far as the trace lets us rebuild it.

    measure._pixel / imaging.pixel_size read pixel (else hfw, else mag); the generic fallback reads stage.tilt
    (height). Real readouts carry tilt under stage, not at the top level (FakeInstrument.readouts mirrors them)."""
    mag = float(acq.get("mag") or controls.get("mag"))
    hfw = 0.127 / mag
    st = {"x": acq.get("stage_x", controls.get("stageX")), "y": acq.get("stage_y", controls.get("stageY")),
          "wd": controls.get("wd"), "tilt": float(controls.get("tilt", 0.0) or 0.0),
          "rot": float(controls.get("rot", 0.0) or 0.0)}
    return {"mag": mag, "hfw": hfw, "pixel": hfw / 1024, "focus": acq.get("focus", controls.get("focus")),
            "dwell": controls.get("dwell"), "detector": controls.get("detector"), "stage": st}


def select_frames(run: dict, events: list[dict], stage_frames: bool, all_frames: bool, limits: dict) -> list[dict]:
    """Readings to replay for one run, in trace order.

    tool:  the frame acquired by each agent measure_feature call (the last acquire before its tool_call event)
    stage: frames acquired by the scripted measure stage (acquires since the previous result / tool_call event, up
           to a measure.result event)  [--stage-frames]
    frame: every other recorded frame  [--all-frames]
    """
    controls = start_controls(run["challenge"])
    controls_known = set()  # keys set in this trace (the rest come from the start snapshot)
    last_acq: dict | None = None
    last_measure: dict | None = None
    pending: list[dict] = []
    items: dict[str, dict] = {}
    order: list[str] = []

    def add(acq_item: dict, selection: str, **extra) -> None:
        key = acq_item["image"]
        rank = {"tool": 0, "stage": 1, "frame": 2}
        if key in items and rank[items[key]["selection"]] <= rank[selection]:
            return
        if key not in items:
            order.append(key)
        items[key] = {**acq_item, "selection": selection, **extra}

    for e in events:
        mod, act, params = e.get("module"), e.get("action"), e.get("params") or {}
        if mod == "instrument" and act == "set":
            apply_set(controls, params, limits)
            controls_known |= set(params)
        elif mod == "instrument" and act == "acquire" and e.get("image"):
            last_acq = {"image": e["image"], "seq": e.get("seq"), "t": e.get("t"), "acq": dict(params),
                        "controls": {k: controls.get(k) for k in ("mag", "srot", "tilt", "rot", "res", "dwell",
                                                                  "focus", "wd", "detector", "stageX", "stageY")},
                        "tilt_from_trace": "tilt" in controls_known,
                        "context": None if last_measure is None else dict(last_measure)}
            pending.append(last_acq)
            if all_frames:
                add(last_acq, "frame")
        elif mod == "measure" and act == "result":
            ans = params.get("answer") or {}
            if stage_frames:
                for it in pending:
                    add(it, "stage")
            pending = []
            v = ans.get("value")
            last_measure = {"value": None if v is None else float(v), "confidence": e.get("confidence"), "debug": {}}
        elif act in ("result", "tool_call"):
            if mod == "agent" and params.get("tool") == "measure_feature":
                rec = parse_recorded(e.get("why", ""))
                if params.get("error") or "error" in rec or last_acq is None or last_acq not in pending:
                    # no frame for this call (e.g. a 502 inside acquire): nothing to replay
                    order.append(f"#err{e.get('seq')}")
                    items[order[-1]] = {"image": None, "seq": e.get("seq"), "selection": "tool", "recorded": rec,
                                        "skip": "tool call failed: no frame" if (params.get("error") or "error" in rec)
                                        else "no acquire before the call"}
                else:
                    add(last_acq, "tool", recorded=rec, tool_seq=e.get("seq"))
            pending = []
    out = [items[k] for k in order]
    for it in out:
        it.update({"run": run["run"], "challenge": run["challenge"], "source": run["source"], "group": run["group"],
                   "run_dir": str(run["dir"])})
    return out


# ---- frames and replay -------------------------------------------------------------------------------------------

def load_frame(run_dir: Path, image: str) -> tuple[np.ndarray | None, str]:
    """(uint16 768x1024 frame, kind). kind: raw16 | 8bit-upsampled | why it could not be loaded.

    The code expects the instrument's 1024x768 uint16 frame with readout pixel = hfw / 1024. The 8-bit copies are
    view8(): contrast-stretched and 2x2-binned to 512x384. They are upsampled back to 1024x768 (bilinear, pixel
    centres aligned) and scaled x257 to the uint16 range, so the readout pixel stays valid; blur and quantisation
    differ from the original, so their readings are flagged."""
    from PIL import Image

    name = Path(image).name
    raw = run_dir / "frames_raw" / name
    if raw.exists():
        a = np.asarray(Image.open(raw))
        if a.shape == (768, 1024):
            return a.astype(np.uint16), "raw16"
    p = run_dir / image
    if not p.exists():
        return None, "missing frame file"
    a = np.asarray(Image.open(p).convert("L"))
    h, w = a.shape
    if abs(w / h - 4 / 3) > 0.02:
        return None, f"8-bit frame {w}x{h} is not 4:3"
    if (h, w) == (768, 1024):
        return a.astype(np.uint16) * 257, "8bit-full"
    import cv2

    up = cv2.resize(a.astype(np.float32), (1024, 768), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.rint(up * 257), 0, 65535).astype(np.uint16), "8bit-upsampled"


def replay_one(item: dict) -> dict:
    """Run measure_feature on one recorded frame; returns the results.jsonl row."""
    from microscopy import challenges, measure

    row = {k: item.get(k) for k in ("run", "challenge", "source", "group", "selection", "image", "seq", "tool_seq")}
    rec = item.get("recorded") or {}
    rv = rec.get("value")
    row.update({"rec_value": rv if rv is not None and math.isfinite(rv) else None,
                "rec_found": None if rv is None else math.isfinite(rv), "rec_good": rec.get("good"),
                "rec_method": rec.get("method"), "rec_truncated": rec.get("truncated")})
    if item.get("skip"):
        row.update({"skip": item["skip"], "frame_kind": None})
        return row
    spec = challenges.spec(item["challenge"])
    img, kind = load_frame(Path(item["run_dir"]), item["image"])
    row["frame_kind"] = kind
    ctl = item["controls"]
    row.update({"mag": item["acq"].get("mag"), "srot": ctl.get("srot"), "tilt": ctl.get("tilt"),
                "tilt_from_trace": item.get("tilt_from_trace"), "res": ctl.get("res"),
                "context_value": (item.get("context") or {}).get("value")})
    if img is None:
        row["skip"] = kind
        return row
    ro = build_ro(item["acq"], ctl)
    row["pixel_m"] = ro["pixel"]
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():  # numpy warnings from the measure code on empty slices: noise in the report
            warnings.simplefilter("ignore", RuntimeWarning)
            m = measure.measure_feature(img, ro, spec, item.get("context"))
    except Exception as e:  # noqa: BLE001 - one bad frame must not stop the replay
        row.update({"error": f"{type(e).__name__}: {e}", "value": None, "good": False, "method": None})
        return row
    det = m.details or {}
    v = float(m.value)
    row.update({"value": v if math.isfinite(v) else None, "good": bool(det.get("good", False)), "method": m.method,
                "n_samples": m.n_samples, "spread": m.spread if math.isfinite(m.spread) else None,
                "reject_reason": det.get("reject_reason") or det.get("dedicated_method_failed") or None,
                "replay_s": round(time.perf_counter() - t0, 3)})
    return row


def score_rows(rows: list[dict]) -> None:
    """Add verdict_now / verdict_before / reproduce_rel to each row in place."""
    from microscopy import challenges

    for r in rows:
        tol = challenges.spec(r["challenge"]).tolerance
        lab = labels_for(r["source"], r["challenge"])
        r["tolerance"] = tol
        r["label"] = lab["label"]
        r["verdict_now"] = "skipped" if r.get("skip") else verdict(r.get("value"), r.get("good"), lab, tol)
        r["verdict_before"] = verdict(r.get("rec_value"), r.get("rec_good"), lab, tol) \
            if r["selection"] == "tool" else None
        r["reproduce_rel"], r["reproduced"] = _reproduction(r)


def _reproduction(r: dict) -> tuple[float | None, bool | None]:
    """(relative difference, within 1 %) between the replayed and the recorded value; None if nothing to compare.
    Both finding nothing (NaN in the trace, NaN now) counts as reproduced."""
    if r["selection"] != "tool" or r.get("skip") or "rec_value" not in r or r.get("rec_found") is None:
        return None, None
    a, b = r.get("rec_value"), r.get("value")
    if not r["rec_found"] or b is None:
        return (0.0, True) if (not r["rec_found"] and b is None) else (None, False)
    if not a:
        return (0.0, True) if b == 0 else (None, False)
    rel = abs(b - a) / abs(a)
    return rel, rel <= 0.01


# ---- summary -----------------------------------------------------------------------------------------------------

def _spread(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if len(vals) < 2:
        return None
    med = float(np.median(vals))
    return (max(vals) - min(vals)) / abs(med) if med else None


def _group_stats(rows: list[dict]) -> dict:
    tool = [r for r in rows if r["selection"] == "tool"]
    done = [r for r in rows if not r.get("skip")]
    good_now = [r for r in done if r.get("good")]
    s = {
        "n": len(rows), "n_tool": len(tool), "n_skipped": len(rows) - len(done),
        "raw16": sum(r.get("frame_kind") == "raw16" for r in rows),
        "8bit": sum((r.get("frame_kind") or "").startswith("8bit") for r in rows),
        "good_before": sum(bool(r.get("rec_good")) for r in tool),
        "good_now": len(good_now), "good_now_tool": sum(bool(r.get("good")) for r in tool if not r.get("skip")),
        "errors_now": sum(bool(r.get("error")) for r in rows),
    }
    for when in ("before", "now"):
        vs = [r.get(f"verdict_{when}") for r in (tool if when == "before" else done)]
        for v in ("correct", "false_accept", "accepted", "missed", "rejected"):
            s[f"{v}_{when}"] = vs.count(v)
    s["accepted_spread_now"] = _spread([r.get("value") for r in good_now])
    s["accepted_median_now"] = float(np.median([r["value"] for r in good_now if r.get("value") is not None])) \
        if any(r.get("value") is not None for r in good_now) else None
    rep = [r for r in tool if r.get("reproduced") is not None]
    s["reproduce_n"] = len(rep)
    s["reproduce_within_1pct"] = sum(bool(r["reproduced"]) for r in rep)
    return s


def summarize(rows: list[dict], meta: dict) -> dict:
    runs: dict[str, dict] = {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)  # type: ignore[arg-type]
    per_run = {}
    for name, rr in runs.items():
        r0 = rr[0]
        lab = labels_for(r0["source"], r0["challenge"])
        per_run[name] = {"challenge": r0["challenge"], "source": r0["source"], "group": r0["group"],
                         "label": lab["label"], "truth": lab["truth"], "wrong": lab["wrong"],
                         "tolerance": r0["tolerance"], **_group_stats(rr)}
    per_ch: dict[str, list[dict]] = {}
    for r in rows:
        per_ch.setdefault(r["challenge"], []).append(r)
    rep_rows = [r for r in rows if r.get("reproduced") is not None]
    by_kind: dict[str, dict] = {}
    for r in rep_rows:
        k = by_kind.setdefault(r.get("frame_kind") or "?", {"n": 0, "within_1pct": 0, "good_flag_match": 0})
        k["n"] += 1
        k["within_1pct"] += bool(r["reproduced"])
        k["good_flag_match"] += r.get("good") == r.get("rec_good")
    not_rep = [{k: r.get(k) for k in ("run", "image", "frame_kind", "rec_value", "value", "rec_method", "method",
                                      "rec_good", "good", "reproduce_rel")}
               for r in rep_rows if not r["reproduced"]]
    return {"meta": meta, "runs": per_run,
            "challenges": {c: _group_stats(rr) for c, rr in sorted(per_ch.items())},
            "total": _group_stats(rows),
            "reproduction": {"n": len(rep_rows), "within_1pct": sum(bool(r["reproduced"]) for r in rep_rows),
                             "by_frame_kind": by_kind, "not_reproduced": not_rep}}


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def summary_md(s: dict) -> str:
    m = s["meta"]
    cov = m.get("coverage") or {}
    lines = [f"# Live replay ({m['selection']})", "",
             f"code `{m.get('git')}`, root `{m['root']}`, {s['total']['n']} readings in {m['wall_s']:.0f} s", ""]
    if cov.get("rows"):
        lines += [(f"manifest: {cov['rows']} rows, {cov['frame_8bit_resolved']} 8-bit frames resolved, "
                  f"{cov['raw16_resolved']}/{cov['raw16_listed']} raw16 resolved; runs not in the manifest: "
                  f"{len(cov['runs_not_in_manifest'])}"), ""]
    lines += [("good before = the trace's good flag (agent measure_feature frames only); FA = false accepts (good=true "
              "but outside tolerance of the truth, or within tolerance of a known-wrong submitted value); correct = "
              "good=true within tolerance of the truth; missed = good=false but within tolerance of the truth; "
              "spread = (max-min)/median of the good=true values now."), "",
              ("| challenge | run | label | n (tool) | raw16/8bit | good before | good now | FA before | FA now "
              "| correct before | correct now | missed now | spread now |"),
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in sorted(s["runs"].items(), key=lambda kv: (kv[1]["challenge"], kv[1]["source"], kv[0])):
        short = name[:15] + ("-L" if name.endswith("-LIVE") else "")
        lab = r["label"] if r["truth"] is None else f"{r['label']} {r['truth']:.4g}"
        if r["wrong"]:
            lab += f" (not {r['wrong'][0]:.4g})"
        lines.append(f"| {r['challenge']} | {r['group']}/{short} | {lab} | {r['n']} ({r['n_tool']}) | "
                     f"{r['raw16']}/{r['8bit']} | {r['good_before']} | {r['good_now']} | {r['false_accept_before']} | "
                     f"{r['false_accept_now']} | {r['correct_before']} | {r['correct_now']} | {r['missed_now']} | "
                     f"{fmt(r['accepted_spread_now'])} |")
    t = s["total"]
    lines += [(f"| **total** | | | {t['n']} ({t['n_tool']}) | {t['raw16']}/{t['8bit']} | {t['good_before']} | "
              f"{t['good_now']} | {t['false_accept_before']} | {t['false_accept_now']} | {t['correct_before']} | "
              f"{t['correct_now']} | {t['missed_now']} | |"), ""]
    lines += ["## Per challenge (all runs)", "",
              "| challenge | n (tool) | good before | good now | FA before | FA now | correct before | correct now |",
              "|---|---|---|---|---|---|---|---|"]
    for c, r in s["challenges"].items():
        lines.append(f"| {c} | {r['n']} ({r['n_tool']}) | {r['good_before']} | {r['good_now']} | "
                     f"{r['false_accept_before']} | {r['false_accept_now']} | {r['correct_before']} | "
                     f"{r['correct_now']} |")
    lines.append("")
    rp = s["reproduction"]
    lines += ["## Reproduction (agent tool frames: replayed value vs the value in the trace)", "",
              f"{rp['within_1pct']}/{rp['n']} within 1 %.", "", "| frame kind | n | within 1 % | good flag same |",
              "|---|---|---|---|"]
    for k, v in sorted(rp["by_frame_kind"].items()):
        lines.append(f"| {k} | {v['n']} | {v['within_1pct']} | {v['good_flag_match']} |")
    if rp["not_reproduced"]:
        lines += ["", "| run | frame | kind | recorded | now | method rec / now | good rec / now | rel diff |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rp["not_reproduced"]:
            lines.append(f"| {r['run'][:30]} | {r['image']} | {r['frame_kind']} | {fmt(r['rec_value'])} | "
                         f"{fmt(r['value'])} | {r['rec_method']} / {r['method']} | {r['rec_good']} / {r['good']} | "
                         f"{fmt(r['reproduce_rel'])} |")
    lines.append("")
    return "\n".join(lines)


def compare_md(a_dir: Path, b_dir: Path) -> str:
    """Before/after table from two summary.json files (per run and total)."""
    a = json.loads((a_dir / "summary.json").read_text())
    b = json.loads((b_dir / "summary.json").read_text())
    cols = ("good_now", "false_accept_now", "correct_now", "missed_now")
    lines = ["# Live replay comparison", "", f"**Before:** `{a_dir}` (code `{a['meta'].get('git')}`)  ",
             f"**After:** `{b_dir}` (code `{b['meta'].get('git')}`)", "",
             "| challenge | run | label | n | " + " | ".join(f"{c.removesuffix('_now')} before -> after" for c in cols)
             + " |", "|---|---|---|---|" + "---|" * len(cols)]

    def cell(x, y) -> str:
        x, y = fmt(x), fmt(y)
        return x if x == y else f"{x} -> **{y}**"

    names = sorted(set(a["runs"]) | set(b["runs"]),
                   key=lambda n: ((b["runs"].get(n) or a["runs"][n])["challenge"], n))
    for n in names:
        ra, rb = a["runs"].get(n, {}), b["runs"].get(n, {})
        r = rb or ra
        lines.append(f"| {r['challenge']} | {r['group']}/{n[:15]} | {r['label']} | {cell(ra.get('n'), rb.get('n'))} | "
                     + " | ".join(cell(ra.get(c), rb.get(c)) for c in cols) + " |")
    ta, tb = a["total"], b["total"]
    lines.append("| **total** | | | " + cell(ta["n"], tb["n"]) + " | "
                 + " | ".join(cell(ta.get(c), tb.get(c)) for c in cols) + " |")
    lines.append("")
    return "\n".join(lines)


# ---- main --------------------------------------------------------------------------------------------------------

class _Serial:
    """In-process stand-in for ProcessPoolExecutor (--workers 1: debuggable, and tests can monkeypatch)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    @staticmethod
    def map(fn, items):
        return map(fn, items)


def _git() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True, check=False).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scripts/replay_live.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, help="the live-traces directory (holds runs/, sandbox_runs/, dataset/)")
    p.add_argument("--runs", nargs="+", help="only runs whose name contains one of these")
    p.add_argument("--challenges", nargs="+", help="only these challenge ids")
    p.add_argument("--stage-frames", action="store_true", help="also replay frames the scripted measure stage took")
    p.add_argument("--all-frames", action="store_true", help="replay every recorded frame of the selected runs")
    p.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU count)")
    p.add_argument("--out", type=Path, help="output dir (default runs/replay-<stamp>)")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                   help="diff two replay output dirs (summary.json); writes AFTER/compare.md")
    a = p.parse_args(argv)

    if a.compare:
        for d in a.compare:
            if not (d / "summary.json").exists():
                print(f"error: {d}/summary.json not found", file=sys.stderr)
                return 2
        md = compare_md(*a.compare)
        print(md)
        (a.compare[1] / "compare.md").write_text(md)
        print(f"Saved to {a.compare[1] / 'compare.md'}", file=sys.stderr)
        return 0
    if a.root is None or not a.root.is_dir():
        print(f"error: --root {a.root} does not exist (the recorded live traces: see docs/LIVE_REPLAY.md)",
              file=sys.stderr)
        return 2
    root = a.root.resolve()
    t0 = time.monotonic()
    runs = discover_runs(root)
    coverage = manifest_coverage(root, runs)
    if a.runs:
        runs = [r for r in runs if any(s in r["run"] for s in a.runs)]
    if a.challenges:
        runs = [r for r in runs if r["challenge"] in a.challenges]
    from microscopy import challenges

    known = set(challenges.challenge_ids())
    runs = [r for r in runs if r["challenge"] in known]
    limits = _schema_limits()
    items = []
    for r in runs:
        items += select_frames(r, load_trace(r["dir"] / "trace.jsonl"), a.stage_frames, a.all_frames, limits)
    if not items:
        print("no readings selected (no measure_feature calls in these runs? try --stage-frames)", file=sys.stderr)
        return 1
    out = a.out or Path("runs") / f"replay-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or os.cpu_count() or 1
    print(f"{len(runs)} runs, {len(items)} readings -> {out} (workers={workers})", file=sys.stderr)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else _Serial() as ex:
        for i, row in enumerate(ex.map(replay_one, items), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(items):
                print(f"[{i}/{len(items)}] {time.monotonic() - t0:.0f} s", file=sys.stderr)
    score_rows(rows)
    selection = "tool frames" + (" + stage frames" if a.stage_frames else "") + (" + all frames" if a.all_frames else "")
    meta = {"root": str(root), "git": _git(), "selection": selection, "runs": [r["run"] for r in runs],
            "coverage": coverage, "wall_s": time.monotonic() - t0,
            "argv": sys.argv[1:] if argv is None else list(argv)}
    with (out / "results.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    s = summarize(rows, meta)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    md = summary_md(s)
    (out / "summary.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
