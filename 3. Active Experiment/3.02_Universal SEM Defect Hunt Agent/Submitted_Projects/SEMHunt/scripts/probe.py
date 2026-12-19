"""How accurate is an answer ON THE SERVER? Practice runs (zero points) that bracket the truth.

A practice session takes three answers and tells only accepted / refused. The solver runs as usual; its answer is
then preceded by answers that the server can accept only if the truth lies on one side of a chosen threshold.

locate tasks (tolerance tol [um], answer p):   p + (tol + eps) along the axis, p - (tol + eps), then p
    -> "low": p is more than eps below the truth on that axis | "high" | "within" (both refused, p accepted) | "wrong"
measure tasks on the generator's grid (step g; cone 0.1 deg, ball 0.1 um, patch 1 um), answer v, G = v snapped:
    thresholds G - 1.5 g, G - 0.5 g, G + 0.5 g (an answer t * (1 - tol) is accepted only if truth <= t)
    -> truth <= G - 2g | truth = G - g | truth = G | truth >= G + g (all refused)

    SEMTWIN_API_KEY=... python scripts/probe.py <task> [n] [--axis x|z] [--eps um]
Rows go to runs/probe.jsonl; the ledger marks these runs "probe" (they do not count in the practice streak).
"""
import argparse, glob, json, math, sys, time
from semhunt import harness
from semhunt.tasks import resolve

GRID = {"cone-angle": (math.radians(0.1), "deg", math.degrees(1.0)), "particle-size": (0.1e-6, "um", 1e6), "patch-unetched": (1e-6, "um", 1e6)}
FIT_KEYS = ("frames", "pitch_um", "rad", "cone", "blur", "cost", "gain", "sides", "scale", "d_um", "shape", "x", "z", "how", "d")


def locate_solver(solve, tol_um, axis, eps, rec):
    def run(sc, ch):
        orig = sc.submit_xz
        rec["folder"] = str(sc.t.trace.folder) if sc.t.trace.folder else None

        def sub(x, z, why=""):
            rec["p"] = [float(x), float(z)]
            c = tol_um + eps
            for label, d in (("low", +c), ("high", -c), ("within", 0.0)):
                r = orig(x + (d if axis == "x" else 0.0), z + (d if axis == "z" else 0.0), why=f"probe {label}")
                if (r or {}).get("correct"):
                    rec["class"] = label
                    return r
            rec["class"] = "wrong"
            return r
        sc.submit_xz = sub
        return solve(sc, ch)
    return run


GRID_CHECK = False       # --grid-check: for specimens down to one or two candidates, thresholds 0.1 grid step either side of them


def wait_for_room(min_free: int, url="https://virtual-sem-hackathon.bracara-photonics.com/v1/status") -> None:
    """Long probe series give way to other teams: hold while the server reports fewer than ``min_free`` free pages."""
    import httpx
    while True:
        try:
            free = (httpx.get(url, timeout=20, trust_env=False).json().get("capacity") or {}).get("pages_free")
        except Exception:
            free = None
        if free is None or free >= min_free:
            return
        print(time.strftime("%H:%M:%S"), f"server has {free} free pages (< {min_free}): waiting a minute", flush=True)
        time.sleep(60)


def load_known(path):
    """The table of specimens met before, read again for every run (another process may be refreshing it)."""
    if not path:
        return None
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def known_steps(known, fit, g, unit, tries=None, default=()):
    """Thresholds for a specimen met before (practice specimens repeat): split what the earlier visits left open.
    ``known``: rows with lo, hi (truth bounds, deg) and either ``tries`` (the practice try numbers at which the
    specimen was met: a practice specimen is a function of the task and the try number) or pitch, fill, lin (the
    bank fit then, deg). ``default``: the (label, threshold) steps a first visit would use. Returns None if new."""
    if not known:
        return None
    row = None
    if tries is not None and any("tries" in k for k in known):
        row = next((k for k in known if tries in (k.get("tries") or ())), None)
    elif fit.get("pitch_um"):
        pitch, fill = round(fit["pitch_um"], 2), 2 * fit["rad"] / fit["pitch_um"]
        row = next((k for k in known if k["pitch"] == pitch and abs(k["fill"] - fill) <= 0.016
                    and abs(k["lin"] / fit["cone"] - 1) < 0.015), None)
    if row is None:
        return None
    gd = g * unit                                       # grid step in the table's unit (deg)
    lo = math.floor(row["lo"] / gd + 1e-6) + 1          # first grid index above lo
    hi = math.floor(row["hi"] / gd + 1e-6) if row["hi"] < 90 else None
    span = (lo * gd, None if hi is None else hi * gd)
    if GRID_CHECK and hi is not None and hi - lo <= 1:
        # is the truth ON the grid? one candidate: (c - 0.1 g, c + 0.1 g]; two: also the gap between them
        th = [lo - 0.1, lo + 0.1] if hi == lo else [lo + 0.1, hi - 0.1, hi + 0.1]
        return [(x * gd / unit, f"<= {x * gd:.2f}") for x in th], span
    if hi is not None and hi - lo <= 3:
        idx = list(range(lo, hi))                       # a threshold after each candidate but the last
        return [((i + 0.5) * gd / unit, f"<= {i * gd:.1f}") for i in idx], span
    # still wide: the first-visit thresholds (centered on this run's answer) that fall inside what is open
    inside = [(t, label) for label, t in default if row["lo"] + 0.3 * gd < t * unit < (row["hi"] if hi is not None else 1e9) - 0.3 * gd]
    if len(inside) >= 2:
        return inside, span
    idx = [lo, lo + 2, lo + 4] if hi is None else [hi - 5, hi - 3, hi - 1]
    return [((i + 0.5) * gd / unit, f"<= {i * gd:.1f}") for i in idx], span


def measure_solver(solve, tol, g, rec, rel=None, wide_above=None, known=None, unit=1.0):
    def run(sc, ch):
        orig = sc.submit_value
        seen = {}
        tr = sc.t.trace
        rec["folder"] = str(tr.folder) if tr.folder else None
        rec["tries"] = ch.get("tries")          # a practice specimen is a function of the task and this number
        dec0 = tr.decision

        def dec(stage, message, **data):
            if message == "bank fit":
                seen.update(data)
            return dec0(stage, message, **data)
        tr.decision = dec

        def sub(v, why=""):
            G = round(v / g) * g
            rec["v"], rec["G"] = float(v), float(G)
            steps = (("<= G-2g", G - 1.5 * g), ("G-g", G - 0.5 * g), ("G", G + 0.5 * g))
            if wide_above is not None and v >= wide_above:      # a grid step is a small part of the tolerance there
                steps = (("<= G-3g", G - 2.5 * g), ("G-2g or G-g", G - 0.5 * g), ("G or G+g", G + 1.5 * g))
                rec["wide"] = True
            if rel:                                   # thresholds as factors of the answer: truth / v in classes
                steps = tuple((f"truth/v <= {k:g}", v * k) for k in rel)
                rec["rel"] = list(rel)
            ks = known_steps(known, seen, g, unit, tries=rec.get("tries"), default=steps if not rel else ())
            if ks is not None:
                steps = tuple((label, t) for t, label in ks[0])
                rec["known"] = list(ks[1])
                if not steps:                              # already pinned: nothing to learn, answer it
                    rec["class"] = "pinned"
                    rec["thresholds"], rec["index"] = [], 0
                    return orig(ks[1][0] / unit, why="probe: truth known from earlier visits")
            rec["thresholds"] = [float(t) for _, t in steps]
            for i, (label, t) in enumerate(steps):
                rec["index"] = i
                r = orig(t * (1 - tol), why=f"probe truth {label}")
                if (r or {}).get("correct"):
                    rec["class"] = label
                    return r
            rec["class"] = (">= G+2g" if rec.get("wide") else ">= G+g") if not rel else f"truth/v > {rel[-1]:g}"
            if "known" in rec:
                rec["class"] = "above the last threshold"
            rec["index"] = len(steps)
            if "known" in rec and len(steps) < 3 and rec["known"][1] is not None:
                return orig(rec["known"][1] / unit, why="probe: the one value left")
            return r
        sc.submit_value = sub
        return solve(sc, ch)
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("n", nargs="?", type=int, default=1)
    ap.add_argument("--axis", default="x"); ap.add_argument("--eps", type=float, default=None)
    ap.add_argument("--wide-above", type=float, default=None, help="measure tasks: above this answer [task unit shown, e.g. deg] the thresholds are two grid steps apart")
    ap.add_argument("--known", default=None, help="measure tasks: JSON list of specimens met before (pitch, fill, lin, lo, hi); their thresholds split what is still open")
    ap.add_argument("--min-free", type=int, default=0, help="before each run, wait while the server has fewer free pages than this")
    ap.add_argument("--grid-check", action="store_true", help="with --known: test whether pinned truths sit on the grid")
    ap.add_argument("--rel", default=None, help="measure tasks: three ascending factors of the answer as thresholds, e.g. 0.975,0.99,1.005")
    a = ap.parse_args()
    GRID_CHECK = a.grid_check
    spec, _ = resolve(a.task)
    solve = harness.warm(a.task)
    for i in range(a.n):
        rec = {}
        if a.min_free:
            wait_for_room(a.min_free)
        if spec.answer == "locate":
            tol_um = spec.tolerance * 1e6
            eps = a.eps if a.eps is not None else 0.05 * tol_um
            axis = a.axis if a.axis in ("x", "z") else "xz"[i % 2]
            run = locate_solver(solve, tol_um, axis, eps, rec)
            rec.update(axis=axis, eps=eps)
        else:
            run = measure_solver(solve, spec.tolerance, GRID[a.task][0], rec, rel=[float(x) for x in a.rel.split(",")] if a.rel else None,
                                 wide_above=None if a.wide_above is None else a.wide_above / GRID[a.task][2],
                                 known=load_known(a.known), unit=GRID[a.task][2])
        r = harness.practice_run(a.task, solve=run, kind="probe")
        folder = rec.pop("folder", None) or max(glob.glob(f"runs/*-practice-{a.task}"), default=None)
        fit = {}
        if folder:
            for line in open(f"{folder}/trace.jsonl"):
                e = json.loads(line)
                if e.get("type") == "decision" and e.get("message") in ("bank fit", "close-up fit", "final fit", "answer"):
                    fit = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in e["data"].items() if k in FIT_KEYS}
        if "no restarts left" in str(r.get("reason")):
            # a practice challenge can be started 1000 times for each key: nothing more to do here with this one
            print(time.strftime("%H:%M:%S"), a.task, "no practice starts left for this key (1000 used): stopped after", i, "runs", flush=True)
            break
        if r.get("opened") is False:
            time.sleep(20.0)                 # the run did not open (sessions in use, the server busy): not at once again
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": a.task, **rec, "fit": fit, "reason": r.get("reason"), "counted_s": r.get("wall_used"), "folder": folder}
        with open("runs/probe.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if spec.answer == "locate":
            print(time.strftime("%H:%M:%S"), a.task, "axis", rec.get("axis"), "eps %.3f um" % rec.get("eps", 0), "|", rec.get("class"), "|", r.get("reason"), flush=True)
        else:
            _, unit, k = GRID[a.task]
            print(time.strftime("%H:%M:%S"), a.task, "v %.4f %s  G %.4g" % (rec.get("v", float("nan")) * k, unit, rec.get("G", float("nan")) * k), "| truth", rec.get("class"), "|", fit, flush=True)
