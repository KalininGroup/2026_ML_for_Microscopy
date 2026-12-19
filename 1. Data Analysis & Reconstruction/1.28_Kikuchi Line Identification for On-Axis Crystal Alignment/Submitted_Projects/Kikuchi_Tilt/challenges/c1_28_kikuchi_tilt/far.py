"""Patterns that bands.py refuses: can its answer still serve as a rough first move? python far.py (after check.py) -> results/far_log.txt
Rule written before patterns 4 and 5 were made: give the rough move if, followed once, it leaves less than 2 degrees in at least 90 % of the refused patterns of sets 4 and 5 together."""
import json, sys
import numpy as np
EYE = {"21.03.15": (.9, -4.6), "21.18.00": (2.6, 2.2), "21.19.13": (1., 3.5), "21.19.56": (.3, 3.6)}       # the four refused open frames: where the bands meet, read by eye on the flattened pattern, degrees right and down of the beam


def turn(a, b):
    """Angle between two directions on the camera, degrees."""
    return abs((np.degrees(np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0])) + 180) % 360 - 180)


def show(t, files):
    R = [r for f in files for r in json.load(open("results/%s.json" % f))]; N = [r for r in R if not r["accepted"]]; K = [r for r in N if len(r["bands"]) >= 4]
    a = np.array([turn(r["pole"], r["tilt"]) for r in K]); e = np.array([np.hypot(*np.subtract(r["pole"], r["tilt"])) for r in K]); g = np.array([np.hypot(*r["pole"]) / np.hypot(*r["tilt"]) for r in K])
    A = [np.hypot(*np.subtract(r["pole"], r["tilt"])) for r in R if r["accepted"]]
    print("%s: %d patterns, %d accepted (worst error %s), %d refused, %d with a rough move" % (t, len(R), len(A), "%.2f" % max(A) if A else "-", len(N), len(K)))
    print("   direction wrong by median %.0f, worst %.0f deg | distance read / true: median %.2f, %.2f to %.2f | tilt left after the move: median %.2f, worst %.2f, below 2 deg in %d of %d refused" % (np.median(a), a.max(), np.median(g), g.min(), g.max(), np.median(e), e.max(), (e < 2).sum(), len(N)))
    for r, x, y in zip(K, a, e):
        if y >= 2 or x > 15: print("   large: true tilt %s, read %s, direction %.0f deg off, left %.2f" % (np.round(r["tilt"], 2).tolist(), np.round(r["pole"], 2).tolist(), x, y))


if __name__ == "__main__":
    show("sets 1 to 3, known when the rule was written", ["simulated", "simulated_2", "simulated_3"])
    if len(sys.argv) < 2: show("set 4, new, 100 nm, 3 to 6 deg", ["simulated_4"]); show("set 5, new, 50 nm, 3 to 6 deg", ["simulated_5"]); show("sets 4 and 5", ["simulated_4", "simulated_5"]); show("set 6, 100 nm, 6 to 10 deg: beyond the search of bands.py, made after the rule was tested", ["simulated_6"])
    # the light rule of baseline.py, the simplest way to say "which way", on the same refused patterns
    from baseline import light; from bands import prepare; from check import noisy; from data import frames; L = []
    for s in (4, 5):
        for k, (g, r) in enumerate(zip(np.load("../../outputs/1.28/sim_%d.npz" % s)["img"], json.load(open("results/simulated_%d.json" % s)))):
            if not r["accepted"]: i = noisy(g, 100 * s + k); L.append(turn(light(i, prepare(i)[2]) - prepare(i)[2], r["tilt"]))
    print("light rule, direction only, sets 4 and 5, the %d refused: wrong by median %.0f, worst %.0f deg" % (len(L), np.median(L), max(L)))
    L = {f["name"][:8]: round(float(turn(light(f["img"], prepare(f["img"])[2]) - prepare(f["img"])[2], EYE[f["name"][:8]]))) for f in frames("../../data/1.28") if f["name"][:8] in EYE}; print("light rule, recorded refused frames, direction off by, deg:", L)
    from tilt import R0, A, pole, correction, direction
    u, _ = direction(A); print("recorded, refused, aperture out. Reference: the meeting point of the bands read by eye, to about 0.3 deg")
    for i, r in enumerate(R0):
        if r["frame"] in EYE: t = EYE[r["frame"]]; print("   %s at %s: rough correction alpha %+.1f, beta %+.1f | direction %.0f deg off, tilt left %.1f of %.1f deg" % (r["frame"], r["tilt"], *correction(i, u), turn(r["pole"], t), np.hypot(*np.subtract(r["pole"], t)), np.hypot(*t)))
    K = [r for r in R0 if not r["accepted"] and r["frame"] not in EYE]; print("recorded, aperture in: %d, with a rough move %d" % (len(K), sum(len(r["bands"]) >= 4 for r in K)))
