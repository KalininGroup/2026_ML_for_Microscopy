"""Is the server's pillar image out of adjustment at the measurement view? A practice run that, before answering,
images fresh fields of the lattice with the stigmator and the focus moved by known amounts, and fits each frame.

    SEMTWIN_API_KEY=... python scripts/cone_optics_probe.py [n runs]      (or --local <cone> for the local page)
"""
import sys, glob, json, math, os
import numpy as np
from semhunt import harness
from semhunt.solvers import _metalens as ml, cone as cn

A_CAND = [(sx * a, sy * b) for a, b in ((0.500, 0.2048), (0.2048, 0.500)) for sx in (-1, 1) for sy in (-1, 1)]
EXTRA = [(-21.0, 20.0), (-14.0, 20.0), (-7.0, 20.0), (0.0, 20.0), (7.0, 20.0), (14.0, 20.0), (21.0, 20.0),
         (-21.0, -20.0), (-14.0, -20.0), (-7.0, -20.0), (0.0, -20.0), (7.0, -20.0), (14.0, -20.0), (21.0, -20.0)]


def probing(solve, rows):
    def run(sc, ch):
        seen = {}
        og, os_ = sc.goto, sc.submit_value

        def goto(x=None, z=None, mag=None, y=None, why="", **extra):
            if why == "measurement field" and "first" not in seen:
                seen["first"] = (x, z, mag)
            if why.startswith("lattice, stigmation"):
                seen["center"] = (x, z)
            return og(x, z, mag=mag, y=y, why=why, **extra)

        def submit(value, why=""):
            lx, lz = seen["center"]
            mag = seen["first"][2]
            sx, sy = sc.t.controls["stigX"], sc.t.controls["stigY"]
            snap = min(A_CAND, key=lambda a: math.hypot(sx + a[0], sy + a[1]))
            plan = [("as set", sx, sy, 0.0), ("stigX -0.04", sx - 0.04, sy, 0.0), ("stigX +0.04", sx + 0.04, sy, 0.0),
                    ("stigY -0.04", sx, sy - 0.04, 0.0), ("stigY +0.04", sx, sy + 0.04, 0.0),
                    ("focus -4 um", sx, sy, -4.0), ("focus +4 um", sx, sy, 4.0),
                    ("stig on the nearest of 8", -snap[0], -snap[1], 0.0),
                    ("stigX +0.02 Y +0.035", sx + 0.02, sy + 0.035, 0.0), ("stigX +0.04 Y +0.07", sx + 0.04, sy + 0.07, 0.0),
                    ("stigX -0.02 Y -0.035", sx - 0.02, sy - 0.035, 0.0)]
            B = cn.bank()
            for (name, ax, ay, dy), (dx, dz) in zip(plan, EXTRA):
                og(lx + dx, lz + dz, mag=mag, y=cn.Y_LAT + dy, why="optics probe: " + name, stigX=ax, stigY=ay)
                f = sc.grab("probe " + name)
                pr = ml.combine_profiles([ml.frame_profile(f.img, f.pix)])
                fit = B.fit(pr["r"], pr["p"], pr["n"], pr["pitch_um"], blur=True)
                rows.append((name, ax - sx, ay - sy, dy, fit["cone"], fit["blur"], fit["cost"] ** 0.5, fit["gain"], fit["rad"]))
            og(y=cn.Y_LAT, why="back to the answer view", stigX=sx, stigY=sy)
            rows.append(("stig as set", sx, sy, snap))
            return os_(value, why=why)

        sc.goto, sc.submit_value = goto, submit
        return solve(sc, ch)
    return run


def show(rows, r):
    fit = r.get("fit") or {}
    print("answer fit: cone %.3f blur %.1f rms %.0f gain %.3f | %s" % (fit.get("cone", 0), fit.get("blur", 0), fit.get("cost", 0) ** 0.5, fit.get("gain", 0), r.get("reason")))
    for row in rows:
        if row[0] == "stig as set":
            print("   stig as set (%+.4f, %+.4f); nearest of the 8 hidden values: A0 = (%+.4f, %+.4f), so the residual would be (%+.4f, %+.4f)" % (row[1], row[2], *row[3], row[1] + row[3][0], row[2] + row[3][1]))
        else:
            print("   %-26s cone %6.3f blur %4.1f rms %3.0f gain %.3f rad %.4f" % (row[0], row[4], row[5], row[6], row[7], row[8]))
    sys.stdout.flush()


if __name__ == "__main__":
    solve = harness.warm("cone-angle")
    if "--local" in sys.argv:
        import random
        from plab import PAGE
        from semhunt.pagesim.page import PageSim
        from stig_bias import orient, A, P, SC, G, GS
        i = sys.argv.index("--local")
        cone = float(sys.argv[i + 1])
        pitch, fill = (float(sys.argv[i + 2]), float(sys.argv[i + 3])) if len(sys.argv) > i + 3 else (0.74, 0.55)
        with PageSim(PAGE) as sim:
            rng = random.Random(5)
            hid = {"A0": orient(rng, A), "P0": orient(rng, P), "SC0": orient(rng, SC), "G0": orient(rng, G), "GS0": orient(rng, GS)}
            rows = []
            r = harness.local_run(sim, "cone-angle", 4001, root=os.environ.get("OPTICS_ROOT", "scratch/optics_local"), dust=0.0, hidden=hid,
                                  opts={"cone_deg": cone, "test_pitch": pitch, "test_fill": fill}, solve=probing(solve, rows))
            print("local, cone", cone, "A0", hid["A0"])
            show(rows, r)
    else:
        for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
            rows = []
            r = harness.practice_run("cone-angle", solve=probing(solve, rows), kind="probe")
            print(max(glob.glob("runs/*-practice-cone-angle")))
            show(rows, r)
