"""N1/N2 nulls: the engine must return the exact answer on inputs where the answer
is exactly known by construction. Run through the production entry point."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import micro_reg as mr  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def synthetic_field(seed=0, h=180, w=200):
    """A textured field built by construction, not by the code under test."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = (
        np.sin(y / 11.0) * np.cos(x / 9.0)
        + 0.6 * np.sin((y + x) / 23.0)
        + 0.4 * rng.standard_normal((h, w))
    )
    from scipy import ndimage as ndi

    return ndi.gaussian_filter(img, 1.5).astype(np.float32)


def main():
    rows = []
    img = synthetic_field(0)
    mask = np.ones(img.shape, bool)

    # N1: identity through the full path
    r = mr.register_similarity(
        img, img, mask, mask,
        thetas=np.array([-2.0, 0.0, 2.0]),
        scales=np.array([0.95, 1.0, 1.05]),
        mirrors=(False,), refine=False,
    )
    rows.append(dict(
        test="N1_identity", theta=r["theta_deg"], scale=r["scale"],
        shift=[int(v) for v in r["shift"]], score=r["score"],
        passed=bool(r["shift"] == (0, 0) and abs(r["theta_deg"]) < 1e-9
                    and abs(r["scale"] - 1.0) < 1e-9 and r["score"] > 0.999),
        expected="shift (0,0), theta 0, scale 1, score > 0.999",
    ))

    # N2: exact integer translation, recovered exactly
    for dy, dx in [(7, -11), (-23, 5), (0, 31)]:
        big = np.zeros((img.shape[0] + 80, img.shape[1] + 80), np.float32)
        oy, ox = 40 + dy, 40 + dx
        big[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        bm = np.zeros(big.shape, bool)
        bm[oy:oy + img.shape[0], ox:ox + img.shape[1]] = True
        r = mr.register_similarity(
            big, img, bm, mask,
            thetas=np.array([0.0]), scales=np.array([1.0]),
            mirrors=(False,), refine=False, min_overlap_frac=0.9,
        )
        rows.append(dict(
            test=f"N2_translation_{dy}_{dx}", theta=r["theta_deg"], scale=r["scale"],
            shift=[int(v) for v in r["shift"]], score=r["score"],
            passed=bool(tuple(r["shift"]) == (oy, ox)),
            expected=f"shift ({oy},{ox})",
        ))

    # N3 (control that must fail): deliberately break N2 by corrupting the moving
    # image, to prove the N2 check is capable of turning red.
    broken = np.random.default_rng(1).standard_normal(img.shape).astype(np.float32)
    big = np.zeros((img.shape[0] + 80, img.shape[1] + 80), np.float32)
    big[40:40 + img.shape[0], 40:40 + img.shape[1]] = img
    bm = np.zeros(big.shape, bool)
    bm[40:40 + img.shape[0], 40:40 + img.shape[1]] = True
    r = mr.register_similarity(
        big, broken, bm, mask, thetas=np.array([0.0]), scales=np.array([1.0]),
        mirrors=(False,), refine=False, min_overlap_frac=0.9,
    )
    rows.append(dict(
        test="N3_deliberate_break", theta=r["theta_deg"], scale=r["scale"],
        shift=[int(v) for v in r["shift"]], score=r["score"],
        passed=bool(tuple(r["shift"]) != (40, 40)),
        expected="N2-style check must NOT return (40,40) on a scrambled moving image",
    ))

    n_pass = sum(1 for x in rows if x["passed"])
    summary = dict(n_tests=len(rows), n_passed=n_pass, all_passed=n_pass == len(rows),
                   rows=rows)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "nulls.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for x in rows:
        print(f"{'ok ' if x['passed'] else 'FAIL'} {x['test']}: shift={x['shift']} "
              f"theta={x['theta']} scale={x['scale']:.4f} score={x['score']:.4f}"
              f"  [expected {x['expected']}]")
    print(f"nulls: {n_pass}/{len(rows)} passed")
    return 0 if n_pass == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
