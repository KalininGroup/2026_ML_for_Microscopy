"""Block `probe`: seed survey, the first step of the workflow for every task.

Before Claude writes anything, the factory runs a tiny probe skill (`survey()` from the skillkit, nothing else) on
each train seed, right after the bench's `prepare`. Claude then sees, seed by seed, what the start state looks like
from the skill's point of view (beam position, lit fraction, contrast, particles, lens readings) next to the
twin's ground truth. That is the data the skill itself must extract first (step 1) before choosing its image
processing: Claude learns which starting states exist (beam off the field, empty area, ...) and plans for them.

Uses the ground truth (factory side only); the delivered skills never see it."""
from __future__ import annotations

import json
from pathlib import Path

from . import bus, config
from .bundler import bundle
from .tasks import TASKS

PROBE_SKILL = '''from skillkit import survey

SKILL = {"name": "probe_%(task)s", "task": "%(task)s", "instrument": "TEM",
         "description": "factory seed survey: step 1 only, changes nothing", "parameters": {}}


def run(microscope, **params):
    return {"state": survey(microscope)}
'''

SHOW = ["flags", "lit_frac", "centre_dx", "centre_dy", "centre_off", "touches_edge", "contrast", "mean",
        "n_particles", "diam_px_median", "aspect_median", "mag", "intensity", "defocus_um", "beam_shift", "stage_um",
        "pixel_nm", "frame_error"]


def _cache_key(task, seeds, cfg, name) -> str:
    """Everything that defines a seed's start: a change in any of them makes a new survey."""
    import hashlib
    from . import evaluator
    chain = bool(getattr(cfg, "chain_start", False)) and task in evaluator.CHAIN_TASKS
    parts = [task, name, sorted(seeds), chain, evaluator.LEFTOVER.get(task, {}), evaluator.START_Z_UM,
             hashlib.sha1(Path(__file__).with_name("skillkit.py").read_bytes()).hexdigest(), PROBE_SKILL]
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def survey_seeds(task: str, seeds, run_dir: Path, cfg, name: str = "probe") -> list[dict]:
    """Seed survey, cached across runs (runs/probe_cache/): the start of a seed is reproducible since the start Z is
    drawn from the seed (two surveys of 30 seeds matched to 0.003 nm, 16 Dec), and a survey costs ~1 min of twin."""
    from .evaluator import evaluate
    d = run_dir / name
    d.mkdir(parents=True, exist_ok=True)
    cache = config.RUNS / "probe_cache" / ("%s-%s.json" % (task, _cache_key(task, seeds, cfg, name)))
    bus.emit("orchestrator", "probe", "survey", seeds=list(seeds))
    if cache.exists() and not getattr(cfg, "fake", False):
        rows = json.loads(cache.read_text())
        bus.status("probe", "ok", "%d seeds from cache %s" % (len(rows), cache.name))
    else:
        path = d / "probe_skill.py"
        path.write_text(bundle(PROBE_SKILL % {"task": task}, emit=False))
        bus.status("probe", "busy", "surveying seeds %s" % list(seeds))
        bus.emit("probe", "evaluator", "probe_skill", seeds=list(seeds))
        ev = evaluate(path, task, list(seeds), d, cfg, name)
        keys = TASKS[task]["truth_keys"]
        rows = []
        for r in ev.get("runs", []):
            st = (r.get("result") or {}).get("state") or {}
            rows.append({"seed": r["seed"], "params": r.get("params", {}), "state": st,
                         "truth": {k: (r.get("truth_before") or {}).get(k) for k in keys},
                         "error": (r.get("error") or "")[-300:]})
        if rows and not ev.get("fatal") and not getattr(cfg, "fake", False) and len(rows) == len(list(seeds)):
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows, default=float))
    (d / "survey.json").write_text(json.dumps(rows, indent=1, default=float))
    if name == "probe":
        bus.emit("probe", "prompt", "seed_survey", seeds=[x["seed"] for x in rows],
                 flags={str(x["seed"]): x["state"].get("flags", []) for x in rows})
    bus.status("probe", "ok" if rows else "fail", "%d seeds surveyed" % len(rows))
    return rows


def _fmt(v):
    if isinstance(v, float):
        return "%.3g" % v
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if v is None:
        return "-"
    return str(v)


def text(rows: list[dict], task: str, labels: dict | None = None) -> str:
    """The survey table Claude reads before writing the first version."""
    if not rows:
        return ""
    labels = labels or {}
    keys = TASKS[task]["truth_keys"]
    cols = [k for k in SHOW if any(k in r["state"] for r in rows)]
    head = ["seed"] + (["condition"] if labels else []) + (["params"] if any(r["params"] for r in rows) else []) \
        + cols + ["TRUE " + k for k in keys]
    lines = [" | ".join(head)]
    for r in rows:
        cells = [str(r["seed"])] + ([labels.get(r["seed"], "-")] if labels else []) \
            + ([json.dumps(r["params"])] if "params" in head else [])
        cells += [_fmt(r["state"].get(k)) for k in cols] + [_fmt(r["truth"].get(k)) for k in keys]
        lines.append(" | ".join(cells))
    return ("Seed survey (step 1, already run by the factory on the train seeds right after the bench's prepare: "
            "what `survey(microscope)` returns at the start of each seed, next to the twin's ground truth). "
            "Use it to see which starting states your skill must handle, and which numbers from survey() tell them "
            "apart:" + (" The train seeds were chosen so that every start condition found in a pool of seeds is "
                        "represented; the validation seeds (hidden from you) cover the same conditions, and the skill "
                        "is frozen only if it succeeds on each of them." if labels else "") + "\n" + "\n".join(lines))


# ---------------------------------------------------------------- seed selection (--select-seeds)
HARD_FLAGS = ("no_beam", "beam_off_centre", "beam_clipped", "empty_field", "saturated", "frame_error")
TRUTH_BIN = {"eucentric_height": "eucentricZ_um", "center_c2_aperture": "c2Aperture", "tem_autofocus": "defocus_nm"}


def conditions(rows: list[dict], task: str) -> dict:
    """seed -> start condition: the hard survey flags (or 'normal'), plus 'small'/'large' start error when the
    task has a ground-truth error (split at the pool's median |error|)."""
    k = TRUTH_BIN.get(task)
    vals = sorted(abs(r["truth"][k]) for r in rows if k and r["truth"].get(k) is not None)
    cut = vals[len(vals) // 2] if vals else None
    out = {}
    for r in rows:
        st = r["state"]
        fl = sorted(f for f in st.get("flags", []) if f in HARD_FLAGS) + (["frame_error"] if st.get("frame_error") else [])
        lab = "+".join(fl) or "normal"
        if cut is not None and r["truth"].get(k) is not None:
            lab += ", %s start error" % ("large" if abs(r["truth"][k]) > cut else "small")
        out[r["seed"]] = lab
    return out


def select(rows: list[dict], task: str, n: int):
    """Pick n seeds covering every start condition, rarest conditions first (round robin)."""
    lab = conditions(rows, task)
    groups: dict = {}
    for r in rows:
        groups.setdefault(lab[r["seed"]], []).append(r["seed"])
    order = sorted(groups, key=lambda g: (len(groups[g]), g))
    picked, left = [], {g: list(v) for g, v in groups.items()}
    while len(picked) < n and any(left.values()):
        for g in order:
            if left[g] and len(picked) < n:
                picked.append(left[g].pop(0))
    counts = {g: len(v) for g, v in groups.items()}
    return picked, lab, counts


def smoke_pair(picked: list, lab: dict, pool_counts: dict) -> tuple:
    """Smoke = a seed of the condition most common in the pool (the usual start) + one of the rarest (picked[0]),
    so a hard start is seen from iteration 1."""
    if len(picked) < 2:
        return tuple(picked)
    common = max(picked, key=lambda s: (pool_counts.get(lab[s], 0), -picked.index(s)))
    hard = picked[0] if picked[0] != common else picked[1]
    return (common, hard)
