"""Block `metrics`: one row per frame a skill acquired, in runs/<run>/metrics.jsonl.

row = context (task, it, stage, seed, frame index, time) + microscope state as set by the skill (seen by the guard,
no extra AutoScript call) + ground truth of the twin at that moment (factory only) + all skillkit metrics.

The time spent here is measured and removed from the skill's timer (the score must not pay for instrumentation).

    python -m skillfactory metrics export [--run ID | --all] [--out metrics.csv]   # flat CSV
    python -m skillfactory metrics analyze --task tem_autofocus [--run ID | --all] # which metric tracks the truth
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from . import bus, config, skillkit

PRIVATE_FIELDS = ("truth",)                                 # never shown to a skill


def path(run: str | None = None) -> Path:
    return config.RUNS / (run or bus.RUN_ID) / "metrics.jsonl"


class FrameLogger:
    """Attached to the guard's Recorder for one seed."""

    def __init__(self, task: str, seed: int, probe=None, keep_truth=None):
        self.task, self.seed, self.probe = task, seed, probe
        self.keep_truth = keep_truth                         # None: keep the whole truth dict
        self.prev, self.n, self.t0 = None, 0, time.time()
        self.rows: list[dict] = []
        self.p = path()
        self.p.parent.mkdir(parents=True, exist_ok=True)

    def on_frame(self, data, pixel_nm, state: dict) -> float:
        """Returns the seconds spent (removed from the skill's time)."""
        t = time.time()
        a = np.asarray(data)
        try:
            m = skillkit.frame_metrics(a, self.prev, pixel_nm, full=True)
        except Exception as e:                               # metrics must never break a run
            m = {"metrics_error": repr(e)}
        truth = {}
        if self.probe:
            try:
                truth = self.probe()
                if self.keep_truth is not None:
                    truth = {k: truth.get(k) for k in self.keep_truth if k in truth}
            except Exception as e:
                truth = {"error": repr(e)}
        row = {"run": bus.RUN_ID, "task": self.task, "it": bus._ctx.get("it"), "stage": bus._ctx.get("stage"),
               "seed": self.seed, "frame": self.n, "t_s": round(t - self.t0, 2), "pixel_nm": pixel_nm,
               "state": state, "truth": truth, "m": m}
        line = (json.dumps(row, default=_plain) + "\n").encode()
        fd = os.open(self.p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        self.rows.append(row)
        self.prev, self.n = a, self.n + 1
        bus.emit("guard", "metrics", "image", seed=self.seed, frame=self.n - 1)
        return time.time() - t


def _plain(v):
    if isinstance(v, (np.generic,)):
        return v.item()
    return str(v)


# ------------------------------------------------------------------ reading, export, analysis
def rows(run: str | None = None, all_runs: bool = False, task: str | None = None) -> list[dict]:
    files = sorted(config.RUNS.glob("*/metrics.jsonl")) if all_runs else [path(run or _last_run())]
    out = []
    for f in files:
        if f.exists():
            out += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return [r for r in out if task is None or r["task"] == task]


def _last_run():
    from .journal import last_run
    return last_run() or bus.RUN_ID


def flat(r: dict) -> dict:
    out = {k: r[k] for k in ("run", "task", "it", "stage", "seed", "frame", "t_s", "pixel_nm")}
    for g in ("state", "truth", "m"):
        for k, v in (r.get(g) or {}).items():
            if isinstance(v, (dict, list)):
                v = json.dumps(v)
            out["%s.%s" % (g, k)] = v
    return out


def export_csv(out: Path, run=None, all_runs=False) -> int:
    rs = [flat(r) for r in rows(run, all_runs)]
    cols = []
    for r in rs:
        cols += [k for k in r if k not in cols]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rs)
    return len(rs)


def _num(v):
    if isinstance(v, bool):
        return float(v)
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def correlations(rs: list[dict], truth_keys, top: int = 8) -> list[dict]:
    """Spearman correlation of every metric with every truth key (and its absolute value), best first."""
    from scipy.stats import spearmanr
    out = []
    mkeys = sorted({k for r in rs for k, v in r["m"].items() if _num(v) is not None})
    for tk in truth_keys:
        for transform, name in ((lambda x: x, tk), (abs, "|%s|" % tk)):
            for mk in mkeys:
                pairs = [(_num(r["truth"].get(tk)), _num(r["m"].get(mk))) for r in rs]
                pairs = [(transform(t), m) for t, m in pairs if t is not None and m is not None]
                if len(pairs) < 8 or len({p[1] for p in pairs}) < 3 or len({p[0] for p in pairs}) < 3:
                    continue
                rho = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])[0]
                if np.isfinite(rho):
                    out.append({"truth": name, "metric": mk, "rho": round(float(rho), 3), "n": len(pairs)})
    out.sort(key=lambda d: -abs(d["rho"]))
    return out[:top]


def analysis_text(task: str, truth_keys, run=None) -> str:
    """For the prompt: what the frames of earlier iterations say about which metric tracks the truth."""
    rs = rows(run, task=task)
    if not truth_keys or len(rs) < 8:
        return ""
    cs = correlations(rs, truth_keys)
    if not cs:
        return ""
    lines = ["%-28s vs %-16s rho=%+.2f (n=%d)" % (c["metric"], c["truth"], c["rho"], c["n"]) for c in cs]
    return ("Image metrics vs ground truth on the %d frames acquired so far for this task (Spearman; the metrics "
            "are the skillkit functions, usable in a skill):\n" % len(rs)) + "\n".join(lines)
