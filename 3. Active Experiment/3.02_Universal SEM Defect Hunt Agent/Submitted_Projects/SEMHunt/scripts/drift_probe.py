"""Does the image creep on the server? A practice run whose solver takes extra frames of fields it has already imaged.

    SEMTWIN_API_KEY=... python scripts/drift_probe.py <task> <why of the frame to repeat> [extra frames] [n runs]
The shifts between consecutive frames of one field are printed (px and nm).
"""
import sys, glob, json
import numpy as np
from PIL import Image
from semhunt import harness
sys.path.insert(0, "scratch")
from shift import shift


def repeating(solve, why_key, extra):
    def run(sc, ch):
        orig = sc.grab
        state = {"n": 0}

        def grab(why="", *a, **kw):
            f = orig(why, *a, **kw)
            if why == why_key and state["n"] < 2:
                state["n"] += 1
                for i in range(extra):
                    orig(f"{why} repeat {state['n']}.{i + 1}", *a, **kw)
            return f
        sc.grab = grab
        return solve(sc, ch)
    return run


if __name__ == "__main__":
    task, why_key = sys.argv[1], sys.argv[2]
    extra = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    solve = harness.warm(task)
    for _ in range(n):
        r = harness.practice_run(task, solve=repeating(solve, why_key, extra), kind="probe")
        folder = max(glob.glob(f"runs/*-practice-{task}"))
        print(folder, r.get("correct"), r.get("reason"))
        frames = []
        for j in sorted(glob.glob(folder + "/frames/*.json")):
            m = json.load(open(j))
            if m.get("why", "").startswith(why_key):
                frames.append((m["why"], m["readouts"]["t"], m["readouts"]["pixel"], m["readouts"].get("charging"), np.asarray(Image.open(j[:-5] + ".png"))))
        for (w0, t0, p0, c0, a), (w1, t1, p1, c1, b) in zip(frames, frames[1:]):
            if "repeat" not in w1:
                continue
            du, dv = shift(a, b)
            print("   %-22s -> %-22s dt %.2f s | shift du %+.2f dv %+.2f px = (%+.1f, %+.1f) nm | charging %s" % (w0, w1, t1 - t0, du, dv, du * p0 * 1e9, dv * p0 * 1e9, c1), flush=True)
