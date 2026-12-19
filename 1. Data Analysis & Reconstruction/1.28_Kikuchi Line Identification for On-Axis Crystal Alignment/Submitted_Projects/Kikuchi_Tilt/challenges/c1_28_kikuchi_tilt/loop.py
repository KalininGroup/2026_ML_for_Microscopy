"""Closed loop in a simulated microscope: read the pattern, tilt, look again, until the zone axis is on the beam. The simulated stage is wrong on
purpose: along the first axis the crystal turns 1.09 degrees per degree asked, as measured for alpha. python loop.py PROCESSES"""
import sys
from multiprocessing import Pool
import numpy as np, cv2
import simulate
from bands import solve, accepted, SCALE
from check import noisy
GAIN, STOP = np.array([1.09, 1.]), .1


def run(k):
    cv2.setNumThreads(1); rng = np.random.default_rng((77, k)); r, a = np.sqrt(rng.uniform(.06, 1)) * 4, rng.random() * 2 * np.pi; t = r * np.array([np.cos(a), np.sin(a)]); path = [float(np.hypot(*t))]
    for move in range(5):
        q = solve(noisy(simulate.one((t, 12, (77, k, move))), 7700 + 10 * k + move))
        if not accepted(q): return path, "no answer"
        c = -(q["pole"] - q["beam"]) / SCALE
        if np.hypot(*c) < STOP: return path, "arrived"
        t = t + GAIN * c; path.append(float(np.hypot(*t)))
    return path, "not arrived"


if __name__ == "__main__":
    with Pool(int(sys.argv[1]), simulate.start, (77,)) as P: R = P.map(run, range(24), chunksize=1)
    for p, w in R: print(w, "true distance from the axis after each move:", " ".join("%.2f" % v for v in p))
    g = [p for p, w in R if w == "arrived"]; print("arrived %d of %d | moves: %s | final true distance median %.3f worst %.3f deg" % (len(g), len(R), np.bincount([len(p) - 1 for p in g]).tolist(), np.median([p[-1] for p in g]), max(p[-1] for p in g)))
