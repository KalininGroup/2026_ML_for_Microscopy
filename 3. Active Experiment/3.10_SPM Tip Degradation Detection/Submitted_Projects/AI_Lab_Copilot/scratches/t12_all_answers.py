"""Track T: every answer of LiveSecondApex on track B's demo test, not only the first four (track B's question, supervisor 23:45).

    python scratches/t12_all_answers.py <weights .pt> [--views 2,4] [--seeds 500-547]

Per seed of `copilot.mcp.real.real_scene`: double tip (`double_tip(seed)`), blunt tip, fresh tip; alarm at the change line 200;
`LiveSecondApex(weights, view=f)` (the panel's own code path, CPU) answers every 16 lines from line 216 to 511 (19 answers).
Reported per view: (a) double tip: share of ALL answers that say present AND have the shift within 5 nm; share present; (b) jumps:
among consecutive answers that both say present, the share whose shifts differ by more than 5 nm; scans with at least one jump;
(c) blunt and fresh: share of all answers wrongly present, and scans with at least one wrong present. Also (a) for answers 1-4 and
5-19 separately, and the first answer with two agreeing in a row (track B's "show after two that agree" rule).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.learned.second_apex import LiveSecondApex   # noqa: E402
from copilot.mcp.real import double_tip, real_scene     # noqa: E402


def answers(live, world):
    live.reset()
    out = []
    for y in range(512):
        rec = world.step()
        if y == 200:
            live.alarm(200)
        a = live.step(rec)
        if a is not None:
            out.append(a)
    return out


def run(weights, view, seeds):
    live = LiveSecondApex(weights, view=view)
    res = {"double": [], "blunt": [], "fresh": []}
    for sd in seeds:
        tip = double_tip(sd); lob = tip.lobes[0]
        for kind, make, i in (("double", real_scene(seed=sd, tip_after=tip), 0), ("blunt", real_scene(seed=sd), 0),
                              ("fresh", real_scene(seed=sd), 1)):
            got = answers(live, make(i))
            pres = [bool(a.present) for a in got]
            ok = [bool(a.present) and np.hypot(a.du_nm - lob.du_nm, a.dv_nm - lob.dv_nm) <= 5 for a in got] if kind == "double" else None
            jumps = [np.hypot(b.du_nm - a.du_nm, b.dv_nm - a.dv_nm) > 5 for a, b in zip(got, got[1:]) if a.present and b.present]
            agree = next((k + 1 for k, (a, b) in enumerate(zip(got, got[1:])) if a.present and b.present
                          and np.hypot(b.du_nm - a.du_nm, b.dv_nm - a.dv_nm) <= 5), None)
            res[kind].append({"seed": sd, "present": pres, "right": ok, "jumps": jumps, "first_agreeing_pair_ends_at_answer": agree})
    d = res["double"]
    allok = np.concatenate([r["right"] for r in d]); allp = np.concatenate([r["present"] for r in d])
    first4 = np.concatenate([r["right"][:4] for r in d]); later = np.concatenate([r["right"][4:] for r in d])
    j = np.concatenate([r["jumps"] for r in d]) if any(r["jumps"] for r in d) else np.zeros(0, bool)
    summary = {
        "answers_per_scan": len(d[0]["present"]),
        "double: all answers present and within 5 nm": float(allok.mean()),
        "double: all answers present": float(allp.mean()),
        "double: answers 1-4 right / 5-19 right": [float(first4.mean()), float(later.mean())],
        "double: jumps > 5 nm between consecutive present answers": float(j.mean()) if len(j) else None,
        "double: scans with at least one jump": int(sum(any(r["jumps"]) for r in d)),
        "double: first agreeing pair ends at answer (median, max; None = never)": [
            float(np.median([r["first_agreeing_pair_ends_at_answer"] for r in d if r["first_agreeing_pair_ends_at_answer"]] or [np.nan])),
            max([r["first_agreeing_pair_ends_at_answer"] or 99 for r in d])],
        "double: scans where the first agreeing pair is right": int(sum(
            r["first_agreeing_pair_ends_at_answer"] is not None and r["right"][r["first_agreeing_pair_ends_at_answer"]] for r in d)),
        "scans": len(d),
    }
    for kind in ("blunt", "fresh"):
        p = np.concatenate([r["present"] for r in res[kind]])
        summary[f"{kind}: all answers wrongly present"] = float(p.mean())
        summary[f"{kind}: scans with at least one wrong present"] = int(sum(any(r["present"]) for r in res[kind]))
    return summary, res


if __name__ == "__main__":
    weights = sys.argv[1]
    views = [int(v) for v in (sys.argv[sys.argv.index("--views") + 1] if "--views" in sys.argv else "2,4").split(",")]
    a, b = (sys.argv[sys.argv.index("--seeds") + 1] if "--seeds" in sys.argv else "500-547").split("-")
    seeds = range(int(a), int(b) + 1)
    out, t0 = {"weights": Path(weights).name, "seeds": f"{a}-{b}"}, time.time()
    for v in views:
        s, detail = run(weights, v, seeds)
        out[f"view {v}x"] = s
        print(f"view {v}x ({time.time()-t0:.0f}s): " + json.dumps(s), flush=True)
    dst = Path(__file__).resolve().parents[1] / "results/track_t" / f"t12_all_answers_{Path(weights).stem}.json"
    dst.write_text(json.dumps(out, indent=1))
    print("written", dst, flush=True)
