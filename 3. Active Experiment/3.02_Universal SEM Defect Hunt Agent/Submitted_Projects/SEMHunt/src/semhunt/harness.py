"""Run a task solver on the local simulator page or on a practice run of the competition server."""
from __future__ import annotations

import importlib

import numpy as np
import json
import os
import time
import traceback
from pathlib import Path

from .instrument import BudgetError, Limits, Tracked
from .scope import Scope
from .tasks import TASKS, resolve
from .trace import Trace

SOLVERS = {"particle-find": "particle", "particle-size": "particle", "pad-crack": "pad_crack", "gap-particle": "gap_particle",
           "track-crack": "track_crack", "track-short": "track_short", "patch-etched": "patch", "patch-unetched": "patch",
           "cone-angle": "cone",
           "lens-diameter": "metrology", "mems-pitch": "metrology", "mems-width": "metrology",
           "pic-grating-pitch": "metrology", "pic-spiral-pitch": "metrology",
           "mems-gap": "metrology", "pic-grating-duty": "metrology",
           "tilt-height": "um_tilt", "pic-cladding": "um_tilt",
           "lens-period": "um_lens", "lens-pillar-diameter": "um_lens",
           "asic-pad": "um_asic", "asic-m1-width": "um_asic", "asic-m2-width": "um_asic", "asic-m3-width": "um_asic",
           "asic-m4-width": "um_asic"}


def solver_for(key: str):
    mod = importlib.import_module(f"semhunt.solvers.{SOLVERS[key]}")
    return mod.SOLVE[key] if hasattr(mod, "SOLVE") else mod.solve      # a module with several protocols names them


def warm(key: str):
    """Import the task's solver and everything it needs BEFORE a run is started: the server's clock runs while the
    client imports and builds tables (2.4 to 3.3 s were lost this way in the first practice runs of a process)."""
    import scipy.fft, scipy.ndimage, scipy.optimize, scipy.spatial, scipy.special   # noqa: F401
    from . import vision as vi
    vi.disc_otf2(np.zeros(1))
    solve = solver_for(key)
    mod = importlib.import_module(f"semhunt.solvers.{SOLVERS[key]}")
    if hasattr(mod, "warm"):
        mod.warm()
    return solve


SECOND_PASS = os.environ.get("SEMHUNT_SECOND_PASS", "1") == "1"
# Control writes overlapped with the wait that follows them (Tracked.overlap), on the server only.
OVERLAP = os.environ.get("SEMHUNT_OVERLAP", "0") == "1"
COLUMN_KEYS = ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "stigX", "stigY", "bsX", "bsY")


def _folder(root, tag, key):
    """A new folder for one run. Two processes that start a run of one task in the same second must not share it
    (their traces and frames would mix): the folder is made here, and the later of two takes a letter after the time."""
    if not root:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for suffix in ("", "b", "c", "d", "e", "f"):
        p = Path(root) / f"{stamp}{suffix}-{tag}-{key}"
        try:
            p.mkdir(parents=True, exist_ok=False)
            return p
        except FileExistsError:
            continue
    return Path(root) / f"{stamp}p{os.getpid()}-{tag}-{key}"


def drift_limit_um(key: str) -> float:
    """Charge drift [um] above which a frame is not used until the drift is cleared (``Scope.undrift``, about 4 s).
    A position answer is off by the drift, which costs 500 points per tolerance: 1 % of the tolerance is the price
    of clearing it. A size is hurt only by the drift's change during a frame (a tenth of it): 0.3 um."""
    from .tasks import TASKS
    spec = TASKS.get(key)
    if spec is None or spec.answer != "locate":
        return 0.3
    return max(0.003, 0.01 * spec.tolerance * 1e6)


def run_on(inst, ch: dict, key: str, folder=None, echo=False, solve=None, t0=None, stream=None, overlap=False, plan=None) -> dict:
    tr = Trace(folder, echo=echo)
    t = Tracked(inst, Limits.from_challenge(ch), tr, timing=ch.get("timing", "wall"), t0_wall=t0)
    t.overlap = bool(overlap)
    if plan is not None:                 # the protocol was chosen from the task's description (planner.py)
        t.answer_scale = plan.scale
        tr.decision("plan", "protocol chosen from the task description", **plan.as_dict())
    if stream is not None:
        t.stream, t.stream_check = stream, os.environ.get("SEMHUNT_STREAM", "") == "check"
    from . import physics as ph
    sc = Scope(t, ph.INSULATION.get(str(ch.get("specimen")), 1.0))
    sc.drift_max_um = drift_limit_um(key)
    out: dict = {"task": key, "tries": ch.get("tries"),      # practice: the try number, which fixes the specimen
                 "folder": str(folder) if folder else None}
    solver = solve or solver_for(key)
    st0 = None
    try:
        st0 = t.state()
        out.update(solver(sc, ch))
    except Exception as e:           # a failed run is a result too
        first, tb = f"{type(e).__name__}: {e}", traceback.format_exc()
        # No answer has gone out, so the run is still open and nothing is lost yet: one more pass from where the
        # instrument stands, with a new Scope, if most of the budget is left. (A scoring run cannot be restarted.)
        again = (SECOND_PASS and t.usage.attempts == 0 and not isinstance(e, BudgetError)
                 and t.actions_left() >= 0.4 * t.limits.actions and t.time_left() >= 0.5 * t.limits.time_s)
        t.settle(swallow=True)
        if again:
            tr.decision("run", "the solver failed before any answer: second pass", error=first, traceback=tb)
            try:
                # the alignment step works from the column controls the run started with: put them back first
                c0 = (st0 or {}).get("controls") or {}
                back = {k: c0[k] for k in COLUMN_KEYS if k in c0}
                if back:
                    t.set(why="second pass: column controls back to their starting values", **back)
                    t.wait(0.2, why="panel refresh")          # the read-outs the alignment starts from follow the set
                sc = Scope(t, ph.INSULATION.get(str(ch.get("specimen")), 1.0))
                sc.drift_max_um = drift_limit_um(key)
                t.state()
                out.update(solver(sc, ch))
                out["second_pass"] = first
            except Exception as e2:
                out.update(ok=False, reason=f"{type(e2).__name__}: {e2} (second pass; first: {first})", traceback=traceback.format_exc())
        else:
            out.update(ok=False, reason=first, traceback=tb)
    t.settle(swallow=True)
    out["budget"] = t.summary()
    out["prepare"] = {k: v for k, v in sc.info.items() if k != "start"}
    out["astig"] = sc.astig
    out["drift"] = {"seen_um": round(sc.drift_seen_um, 4), "cleared": sc.drift_cleared, "limit_um": sc.drift_max_um}
    tr.write_run({k: v for k, v in out.items() if k not in ("frame",)})
    tr.close()
    if stream is not None:
        stream.close()
    return out


def _stream_for(c, s):
    """The scan-line stream of a server session, connecting in the background; None when switched off."""
    if os.environ.get("SEMHUNT_STREAM", "1") == "0":
        return None
    try:
        from .stream import FrameStream
        return FrameStream().start(c.url, s.id, c.key)
    except Exception:
        return None


def local_run(sim, key: str, seed: int, root=None, echo=False, solve=None, **cfg) -> dict:
    """One run on the local page. Adds the ground truth: ``error`` (um or relative) and the judge's verdict."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from plab import setup
    ch = setup(sim, key, seed, **cfg)
    out = run_on(sim, ch, key, _folder(root, f"local{seed}", key), echo, solve)
    out["seed"], out["specimen"] = seed, ch["specimen"]
    out["truth"] = ch["truth"]
    v = out.get("verdict") or {}
    out["correct"], out["error"], out["reason"] = v.get("correct", False), v.get("error"), v.get("reason", out.get("reason"))
    out["sim_s"] = out["budget"]["sim_s"]
    return out


def practice_run(key: str, root="runs", echo=False, solve=None, fresh=True, adopt=False, kind="practice",
                 by_description: bool = False, describe_as: dict | None = None) -> dict:
    """One practice run on the competition server (practice ids only; zero points).
    ``adopt``: use the task's session if one is already open (left by a start whose reply was lost).
    ``kind``: the ledger's label; runs that send deliberately wrong answers first (scripts/probe.py) use "probe" so
    that they do not count in the practice streak."""
    from .client import connect
    spec, _ = resolve(key)
    task = spec.practice_id
    c = connect()
    plan = None
    if by_description:
        # The task id only opens the run: the protocol comes from the description, read before the clock starts.
        # ``describe_as`` puts another description in place of the server's (a test of the reader).
        from . import planner
        try:
            ch0 = c.challenge(task)
        except Exception as e:
            return {"task": key, "ok": False, "correct": False, "opened": False, "reason": f"run not opened: {type(e).__name__}: {str(e)[:120]}",
                    "budget": {"actions_used": 0, "sim_s": 0.0, "wall_s": 0.0}}
        plan = planner.plan(describe_as if describe_as is not None else ch0, toolbox=os.environ.get("SEMHUNT_TOOLBOX", "hunt"))
        if plan.protocol is None:
            return {"task": key, "ok": False, "correct": False, "opened": False, "plan": plan.as_dict(),
                    "reason": "run not opened: no protocol for this description (" + "; ".join(plan.notes)[:200] + ")",
                    "budget": {"actions_used": 0, "sim_s": 0.0, "wall_s": 0.0}}
        key = plan.protocol
        if describe_as is not None and plan.scale != 1.0:
            plan.notes.append(f"the description asks for {plan.unit}; this server judges in SI, so the factor {plan.scale:g} is not applied here")
            plan.scale = 1.0
    solve = solve or warm(key)
    try:
        ch = c.challenge(task)
        t0 = time.monotonic()
        s = c.adopt(task) if adopt else None
        if s is None:
            s = c.open_run(task, fresh=bool(fresh and ch["status"] != "available"))
    except Exception as e:            # the run did not open: nothing was spent
        return {"task": key, "ok": False, "correct": False, "opened": False, "reason": f"run not opened: {type(e).__name__}: {str(e)[:120]}",
                "budget": {"actions_used": 0, "sim_s": 0.0, "wall_s": 0.0}}
    ch = {**ch, **{k: v for k, v in s.challenge.items() if k in ("status", "tries", "attempts_left")}}
    out = run_on(s, ch, key, _folder(root, "practice", key), echo, solve, t0=t0, stream=_stream_for(c, s), overlap=OVERLAP, plan=plan)
    if plan is not None:
        out["plan"] = plan.as_dict()
    try:
        c.drop_practice_sessions({task})          # free the operator's session slot (two at most)
    except Exception:
        pass
    out["specimen"], out["tries"] = ch.get("specimen"), ch.get("tries")
    v = out.get("verdict") or {}
    out["correct"], out["reason"] = v.get("correct", False), v.get("reason", out.get("reason"))
    out["wall_used"] = (out["budget"].get("server_run") or {}).get("wall_used")
    out["opened"], out["drops"] = True, c.transport_drops
    _ledger(root, {"task": key, "kind": kind, "correct": bool(out["correct"]), "reason": out.get("reason"),
                   "wall_used": out["wall_used"], "actions": out["budget"]["actions_used"], "tries": out.get("tries")})
    return out


def um_run(key: str, root="runs", echo=True, any_moment: bool = False, dry: bool = False) -> dict:
    """THE run of one of the sixteen measurements of challenge 3.3 (``um-<key>``): one submission, no restart, and no
    practice twin to prove the solver on. Nothing is started unless

    * the reader, given the server's description without the id, names this same protocol;
    * the description's tolerance and answer kind are the ones the protocol was rehearsed against;
    * the task is still 'available' for this operator;
    * the line is good (``preflight``; ``any_moment`` overrides only this).
    """
    from .client import connect
    from .tasks import METROLOGY
    from . import planner
    spec, task = METROLOGY[key], "um-" + key
    c = connect(allow_scoring=True)
    ch = c.challenge(task)
    plan = planner.plan_um_from_words({k: v for k, v in ch.items() if k not in ("id", "title")})
    if plan.protocol != key:
        raise ScoringNotReady(f"{task}: the reader names '{plan.protocol}' for this description, not '{key}' ({'; '.join(plan.notes)}); nothing was started")
    fmt = ch.get("answer_format") or {}
    if fmt.get("type") != "measure" or fmt.get("tolerance_unit") != "relative" or abs(float(fmt.get("tolerance") or 0) - spec.tolerance) > 1e-9:
        raise ScoringNotReady(f"{task}: the answer format {fmt} is not the one rehearsed (measure, relative {spec.tolerance}); nothing was started")
    if ch.get("status") != "available":
        raise ScoringNotReady(f"{task} is '{ch.get('status')}', not 'available', for this operator: it cannot be started again")
    solve = warm(key)
    pf = preflight(c, spec, task=task)
    if echo:
        print("preflight:", pf, "| plan:", plan.protocol, "from", plan.source, flush=True)
    if not any_moment and (pf["latency_s"] > PREFLIGHT_MEDIAN_S or pf["latency_p90_s"] > PREFLIGHT_P90_S or pf["load1"] > 0.5 * pf["cpus"]):
        raise ScoringNotReady(f"{task}: not a good moment (20 calls: median {pf['latency_s']} s, 90th percentile {pf['latency_p90_s']} s; "
                              f"limits {PREFLIGHT_MEDIAN_S} and {PREFLIGHT_P90_S}; load {pf['load1']} on {pf['cpus']} cores); nothing was started")
    if dry:                                     # every check made, nothing started (read-only calls)
        return {"task": key, "ok": True, "opened": False, "ready": True, "preflight": pf, "plan": plan.as_dict(), "start": (ch.get("start") or {}).get("controls")}
    t0 = time.monotonic()
    s = c.open_run(task)                        # one start, never repeated; a lost reply is recovered from the session list
    ch = {**ch, **{k: v for k, v in s.challenge.items() if k in ("status", "tries", "attempts_left")}}
    out = run_on(s, ch, key, _folder(root, "UM", key), echo, solve, t0=t0, stream=_stream_for(c, s), overlap=OVERLAP, plan=plan)
    v = out.get("verdict") or {}
    out["correct"], out["reason"], out["score"] = v.get("correct", False), v.get("reason", out.get("reason")), v.get("score")
    out["wall_used"] = (out["budget"].get("server_run") or {}).get("wall_used")
    out["opened"], out["drops"], out["specimen"], out["plan"] = True, c.transport_drops, ch.get("specimen"), plan.as_dict()
    try:
        out["final"] = {k: v for k, v in c.challenge(task).items() if k in ("status", "score", "best", "attempts_left")}
    except Exception:
        pass
    _ledger(root, {"task": key, "kind": "um", "correct": bool(out["correct"]), "reason": out.get("reason"), "score": out.get("score"),
                   "wall_used": out["wall_used"], "actions": out["budget"]["actions_used"]})
    return out


def _ledger(root, row: dict) -> None:
    """Append one line to ``<root>/ledger.jsonl``: the record of practice and scoring runs on the server."""
    if not root:
        return
    Path(root).mkdir(parents=True, exist_ok=True)
    with open(Path(root) / "ledger.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}) + "\n")


def practice_streak(key: str, root="runs") -> int:
    """Number of consecutive accepted practice runs of ``key`` at the end of the ledger."""
    p = Path(root) / "ledger.jsonl"
    if not p.exists():
        return 0
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    n = 0
    for r in reversed([r for r in rows if r.get("task") == key and r.get("kind") == "practice"]):
        if not r.get("correct"):
            break
        n += 1
    return n


class ScoringNotReady(RuntimeError):
    pass


def preflight(c, spec, n: int = 20, task: str | None = None) -> dict:
    """Is this a good moment for a run that counts? Median latency of ``n`` cheap calls and the machine's load.

    The score falls by 1.1 points for every second on the server's clock, and that clock counts our compute and our
    round trips: a busy machine or a slow line costs points that no code can win back."""
    import statistics
    lat = []
    for _ in range(n):
        t = time.monotonic()
        c.challenge(task or spec.practice_id)
        lat.append(time.monotonic() - t)
    load1 = os.getloadavg()[0]
    lat_s = sorted(lat)
    # Inside a batch job on a shared cluster node the load average is everybody's and the job's cores are its own:
    # the load says nothing there, and is reported as 0 with the number of cores the job was given.
    cpus = os.cpu_count() or 1
    if os.environ.get("SLURM_JOB_ID") and hasattr(os, "sched_getaffinity"):
        cpus, load1 = len(os.sched_getaffinity(0)), 0.0
    return {"latency_s": round(statistics.median(lat), 3), "latency_p90_s": round(lat_s[min(len(lat_s) - 1, int(0.9 * len(lat_s)))], 3),
            "latency_max_s": round(max(lat), 3), "load1": round(load1, 1), "cpus": cpus}


# A good moment, measured: 20 cheap calls have a median of 0.15 to 0.18 s and a 90th percentile below 0.3 s. On Dec 16
# from 07:56 to 08:15 the line (or this machine, swapping) was bad without being down: single calls of 1 to 34 s, and
# the practice runs of those minutes counted 12 to 65 s a task against 2 to 4 s (sum of eight tasks 220 s against
# 25 s: about 200 points). The median of five calls, limit 0.7 s, would have let most of those starts through.
PREFLIGHT_MEDIAN_S = 0.30
PREFLIGHT_P90_S = 0.50


TWIN_FIELDS = ("answer", "answer_format", "timing", "clock", "specimen", "locked")


def twin_check(c, spec) -> list[str]:
    """Does the scoring task differ from its practice twin in anything the solver was not proven on? Read-only.

    Compares the public descriptions: answer format and tolerance, timing, clock, specimen, the locked controls and
    actions, the scoring notes, and the kind of start state (same controls; the same detector and resolution names
    that practice starts with). The practice runs prove the solver only as far as the scoring task is the same task."""
    a, b = c.challenge(spec.practice_id), c.challenge(spec.scoring_id)
    out = [f"{k}: practice {a.get(k)!r}, scoring {b.get(k)!r}" for k in TWIN_FIELDS if a.get(k) != b.get(k)]
    if (a.get("scoring") or {}).get("notes") != (b.get("scoring") or {}).get("notes"):
        out.append("the scoring notes differ")
    ca, cb = (a.get("start") or {}).get("controls") or {}, (b.get("start") or {}).get("controls") or {}
    if set(ca) != set(cb):
        out.append(f"start controls differ: {sorted(set(ca) ^ set(cb))}")
    known = {"detector": {"etd", "bse", "inlens"}, "res": {"1024x768", "512x384"}}
    for k, v in cb.items():
        if isinstance(v, (str, bool)) and v not in known.get(k, {ca.get(k)}):
            out.append(f"start control {k} = {v!r} was not met in practice")
    lim = b.get("budget") or {}
    if lim.get("dose") is not None or (b.get("scoring") or {}).get("dose_ref") is not None:
        out.append("the scoring task has a dose budget or a dose term; practice has none")
    return out


def scoring_run(key: str, root="runs", echo=True, min_streak: int = 5, force: bool = False, any_moment: bool = False) -> dict:
    """THE scoring run of a task: one attempt, no restart, published on the leaderboard.

    Refused unless the last ``min_streak`` practice runs of the task in the ledger were all accepted (``force``
    overrides that, not the one-attempt rule). The caller (``run.py``) asks for both scoring flags first.
    Refused as well at a bad moment (slow line or busy machine, see ``preflight``); only ``any_moment`` overrides
    that, so that forcing the streak does not also switch off the check of the line.
    """
    from .client import connect
    spec, _ = resolve(key)
    streak = practice_streak(key, root)
    if streak < min_streak and not force:
        raise ScoringNotReady(f"{key}: only {streak} consecutive accepted practice runs in {root}/ledger.jsonl; {min_streak} are required")
    c = connect(allow_scoring=True)
    solve = warm(key)
    pf = preflight(c, spec)
    if echo:
        print("preflight:", pf, flush=True)
    if not any_moment and (pf["latency_s"] > PREFLIGHT_MEDIAN_S or pf["latency_p90_s"] > PREFLIGHT_P90_S or pf["load1"] > 0.5 * pf["cpus"]):
        raise ScoringNotReady(f"{key}: not a good moment (20 calls: median {pf['latency_s']} s, 90th percentile {pf['latency_p90_s']} s; "
                              f"limits {PREFLIGHT_MEDIAN_S} and {PREFLIGHT_P90_S}; load {pf['load1']} on {pf['cpus']} cores, limit half of them); "
                              "nothing was started. Try again at a better moment, or pass --any-moment")
    diff = twin_check(c, spec)
    if echo:
        print("scoring task against its practice twin:", diff or "same task", flush=True)
    if diff and not force:
        raise ScoringNotReady(f"{key}: the scoring task differs from the practice task the solver was proven on: {diff}; "
                              "nothing was started. Read the differences, then pass --force if they do not matter")
    ch = c.challenge(spec.scoring_id)
    if ch.get("status") != "available":
        raise ScoringNotReady(f"{spec.scoring_id} is '{ch.get('status')}', not 'available': it has been started before and cannot be restarted")
    try:
        c.drop_practice_sessions()              # an operator holds two sessions at most: a practice session left open
    except Exception:                           # would have the start refused (429; nothing spent, but nothing run)
        pass
    t0 = time.monotonic()
    s = c.open_run(spec.scoring_id)             # one start, never repeated; a lost reply is recovered from the session list
    ch = {**ch, **{k: v for k, v in s.challenge.items() if k in ("status", "tries", "attempts_left")}}
    out = run_on(s, ch, key, _folder(root, "SCORING", key), echo, solve, t0=t0, stream=_stream_for(c, s), overlap=OVERLAP)
    v = out.get("verdict") or {}
    out["correct"], out["reason"], out["score"] = v.get("correct", False), v.get("reason", out.get("reason")), v.get("score")
    out["wall_used"] = (out["budget"].get("server_run") or {}).get("wall_used")
    out["opened"], out["drops"], out["specimen"] = True, c.transport_drops, ch.get("specimen")
    try:
        out["final"] = {k: v for k, v in c.challenge(spec.scoring_id).items() if k in ("status", "score", "best", "attempts_left")}
    except Exception:
        pass
    _ledger(root, {"task": key, "kind": "SCORING", "correct": bool(out["correct"]), "reason": out.get("reason"), "score": out.get("score"),
                   "wall_used": out["wall_used"], "actions": out["budget"]["actions_used"], "final": out.get("final")})
    return out
