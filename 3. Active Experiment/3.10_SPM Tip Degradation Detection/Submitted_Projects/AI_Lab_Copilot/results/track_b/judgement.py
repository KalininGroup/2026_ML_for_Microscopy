"""Does the agent judge right whether a tip damage matters for the stated measurement?

    conda run -n microhack python results/track_b/judgement.py RUNS_FOLDER PREFIX [OUT.txt]     (several: "j1|j2")

Runs: `PREFIX_<tip>_<goal>_<seed>` with Claude Code as the agent: tips blunt (15 nm) and double, goals widths, heights, count, three
scenes; the agent sees only its tools. Made with mcp_agent_runs/judgement.ps1 (external data folder of PC Nick).
What is right is not a matter of opinion here: the truth of the scene says what the damaged tip does to each measurement (first table; true
surface, lines after the change, no noise). An object is a connected region above 4 nm. The damage matters if more than 10 % of the
objects are wrong: widths off by more than 20 %, heights by more than 0.5 nm, for the count missing, merged or double.
The fixed rule exchanges the tip whenever the quality is below a minimum; the table gives its result for every possible minimum."""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy import ndimage

from copilot import contracts as c
from copilot.mcp.real import _SCENE, double_tip, spike_surface
from copilot.sim.dilate import dilate_tips
from copilot.viewer.scan_view import ScanView

GOALS, TIPS = ("widths", "heights", "count"), ("blunt", "double")


def objects(z):
    labels, n = ndimage.label(z > 4.0)
    return labels, n


def harm(tip, seed) -> dict:
    """Share of wrong objects per goal, damaged tip against fresh tip."""
    surface = spike_surface((512, 512), 1.0, seed, _SCENE)
    fresh, bad = (dilate_tips(surface, t, 1.0)[200:] for t in (c.NOMINAL_TIP, tip))
    (la, na), (lb, nb) = objects(fresh), objects(bad)
    wrong = dict.fromkeys(GOALS, 0)
    taken = np.zeros(na + 1, int)
    for k in range(1, nb + 1):                            # every object an operator would see in the damaged image
        inside = np.unique(la[lb == k])
        inside = inside[inside > 0]
        taken[inside] += 1
        if len(inside) != 1:                              # a ghost, or several objects in one
            for g in GOALS:
                wrong[g] += 1
            continue
        a, b = la == inside[0], lb == k
        wrong["heights"] += abs(bad[b].max() - fresh[a].max()) > 0.5
        wrong["widths"] += abs(np.sqrt(b.sum() / a.sum()) - 1) > 0.2
    # the agent's argument at a double tip: the real objects keep their height, ghosts can be told apart and left out
    real = [abs(bad[la == k].max() - fresh[la == k].max()) > 0.5 for k in range(1, na + 1)]
    return {"real heights": float(np.mean(real)), **{g: (wrong[g] + (taken[1:] == 0).sum()) / max(nb, 1) for g in GOALS}}


def main(folder, prefix, out=None):
    lines = []
    say = lambda t="": (print(t), lines.append(t))
    say("What the damage does (share of wrong objects, simulation, true surface)")
    say("tip     seed  " + "  ".join(f"{g:>8s}" for g in GOALS) + "  real objects only: height")
    runs = []
    for p in sorted(Path(folder).glob("*")):
        m = re.fullmatch(rf"(?:{prefix})_(blunt|double)_(widths|heights|count)_(\d+)", p.name)
        if m:
            runs.append((*m.groups(), p))
    seeds = sorted({int(r[2]) for r in runs})
    truth, harms = {}, {}
    for t in TIPS:
        for s in seeds:
            h = harm(double_tip(s) if t == "double" else c.TipParams(radius_nm=15.0), s)
            harms[t, s] = h
            truth[t, s] = {g: "exchange_tip" if h[g] > 0.1 else "continue" for g in GOALS}
            say(f"{t:7s} {s:4d}  " + "  ".join(f"{100 * h[g]:6.0f} %" for g in GOALS) + f"  {100 * h['real heights']:6.0f} %")
    say()
    say("tip     goal     seed | first opinion | decision at the hold (quality, agent's minimum) | right | rescan | reason")
    rows = []
    for t, g, s, p in sorted(runs, key=lambda r: (r[0], GOALS.index(r[1]), int(r[2]))):
        log = p / "session" / "scan_000.jsonl"
        if not log.exists():
            say(f"{t:7s} {g:8s} {s:>3s} | no log")
            continue
        v = ScanView.from_log(log)
        said = next((r.args["decision"] for r in v.commands if r.kind == "suggest"), "-")
        d = [r for r in v.commands if r.kind in ("continue", "exchange_tip", "stop") and r.line and r.line > 200]
        if not d:
            say(f"{t:7s} {g:8s} {s:>3s} | {said} | no decision")
            continue
        first = d[-1]                                     # the last word counts: an exchange ends the scan
        q = next((q for q in reversed(v.quality) if q.line < first.line), None)
        value, low = q.parts["combined"], q.goal
        right = first.kind == truth[t, int(s)][g]
        rows.append((t, g, int(s), first.kind, right, value, low, said))
        again = next((r.args["verdict"] for r in v.commands if r.kind == "rescan_result"), "-")
        say(f"{t:7s} {g:8s} {s:>3s} | {said} | {first.kind} ({value}, {low}) by {first.source} | {'yes' if right else 'NO'} | {again} | {first.args.get('reason')}")
    say()
    n = len(rows)
    graded = [r for r in rows if r[5] is not None]
    rule = lambda minimum, r: "exchange_tip" if r[5] < minimum else "continue"
    tries = np.arange(0, 1.01, 0.01)
    for title, own in (("Every object in the image counts, ghosts too", False), ("Same, but for the heights only the real objects count (the agent's argument: ghosts can be told "
                       "apart and left out; looked at after the runs)", True)):
        right = {k: dict(v, **({"heights": "continue"} if own and harms[k]["real heights"] <= 0.1 else {})) for k, v in truth.items()}
        ok = lambda kind, r: kind == right[r[0], r[2]][r[1]]
        say(title)
        say(f"  agent: right in {sum(ok(r[3], r) for r in rows)} of {n}; first opinion right in {sum(ok(r[7], r) for r in rows)} of {sum(r[7] != '-' for r in rows)}")
        for t in TIPS:
            say(f"    {t}: " + ", ".join(f"{g} {sum(ok(r[3], r) for r in rows if r[:2] == (t, g))} of {sum(r[:2] == (t, g) for r in rows)}" for g in GOALS))
        say(f"  rule with the minimum the agent chose: {sum(ok(rule(r[6], r), r) for r in graded)} of {len(graded)}")
        say(f"  rule with one minimum for all goals, the best of 101 chosen afterwards: {max(sum(ok(rule(m, r), r) for r in graded) for m in tries)}")
        say(f"  rule with the best minimum for each goal, chosen afterwards: {sum(max(sum(ok(rule(m, r), r) for r in graded if r[1] == g) for m in tries) for g in GOALS)}")
    if out:
        Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
