"""No-leakage control for the uncertainty model.

C2a in the frozen battery proves the reconstruction never reads the pixels it
must predict. It says nothing about sigma, which is a separate function taking
the current frame. If sigma could see the truth inside a gap, every coverage
number in this entry would be inflated.

The test: perturb the truth inside the mask to random noise and demand sigma
come back bit-identical, on four mask types. The mutation deliberately makes
sigma read the gap, and must be caught.

Usage: python -I src/check_sigma_leak.py
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    coef = json.load(open(os.path.join(ROOT, "results", "sigma_model.json")))["coef"]
    trips = C.triplets(C.index_sequences(os.path.join(ROOT, "data", "Images")),
                       C.HELD_SESSIONS)
    _, p0, p1, p2 = trips[0]
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    rng = np.random.default_rng(0)
    out, ok = {}, True
    for kind in ["lines_regular", "holes", "pixel_runs", "region"]:
        miss = C.make_mask(f2.shape, kind, 0.5, np.random.default_rng(1))
        clean = C.sigma_predict(C.sigma_features(miss, f1, f0, f2), coef)
        bad = f2.copy()
        bad[miss] = rng.random(int(miss.sum())).astype(np.float32)
        pert = C.sigma_predict(C.sigma_features(miss, f1, f0, bad), coef)
        same = bool(np.array_equal(clean, pert))
        ok &= same
        out[kind] = dict(max_abs_delta=float(np.max(np.abs(clean - pert))),
                         bit_identical=same)
        print(f"  {kind:14s} bit-identical: {same}")

    def leaky(miss, prev, prev2, cur):
        X = C.sigma_features(miss, prev, prev2, cur)
        X[..., 3] = np.log1p(1e4 * np.abs(cur - prev))
        return X

    miss = C.make_mask(f2.shape, "holes", 0.5, np.random.default_rng(1))
    bad = f2.copy()
    bad[miss] = rng.random(int(miss.sum())).astype(np.float32)
    a = C.sigma_predict(leaky(miss, f1, f0, f2), coef)
    b = C.sigma_predict(leaky(miss, f1, f0, bad), coef)
    fired = not np.array_equal(a, b)
    ok &= fired
    out["mutation_leaky_sigma"] = dict(fires=bool(fired),
                                       max_abs_delta=float(np.max(np.abs(a - b))))
    print(f"  mutation (sigma made to read the gap): fires: {fired}")
    out["verdict"] = "PASS" if ok else "FAIL"
    with open(os.path.join(ROOT, "results", "sigma_leak_check.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("sigma no-leakage:", out["verdict"], "(4 masks + 1 mutation)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
