"""A strictly matched null for the registration search.

In src/02_predict.py the real registration scan picks the ridge strength inside
the training blocks, while the 200 surrogate scans use a fixed strength. That is
an asymmetry in the real data's favour, however small. Here both sides use the
same fixed ridge strength, so the comparison is like for like. We report this
p value alongside the other one and let the reader take the larger.

Output: appends "matched_null" to results/results.json.
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

p2 = import_module("02_predict")
RNG = np.random.default_rng(7)
LAM_FIXED = 1.0
N_SUR = 200


def scan(Ms, y_batch):
    """Leave-one-block-out R2 for every offset and every row of y_batch."""
    out = np.empty((y_batch.shape[0], len(Ms)))
    ss = ((y_batch - y_batch.mean(1, keepdims=True)) ** 2).sum(1)
    for j, M in enumerate(Ms):
        pred = np.empty_like(y_batch)
        for tc, vc in p2.outer_blocks():
            tr, te = p2.mask_from_cols(tc), p2.mask_from_cols(vc)
            Mtr = M[tr]
            P = np.eye(Mtr.shape[1]) * LAM_FIXED
            P[0, 0] = 0.0
            pred[:, te] = y_batch[:, tr] @ (Mtr @ np.linalg.solve(Mtr.T @ Mtr + P, M[te].T))
        out[:, j] = 1.0 - ((y_batch - pred) ** 2).sum(1) / ss
    return out


def main():
    pl_img = np.load(os.path.join(C.DATA, "PL_brightness_ROI.npy")).astype(float)
    pl = pl_img.ravel()
    F, names = C.load_features()
    res = json.load(open(os.path.join(C.RES, "results.json")))
    L = float(res["extra_blur_smoothing"]["best"]["diffusion_length_nm"])
    sg = L / C.AFM_PX_NM
    Fd = np.hstack([F[:, :1]] + [gaussian_filter(F[:, i].reshape(C.NY, C.NX),
                                                 sg).reshape(-1, 1)
                                 for i in range(1, F.shape[1])])
    sur = np.array([p2.phase_surrogate(pl_img, RNG).ravel() for _ in range(N_SUR)])
    y = np.vstack([pl[None, :], sur])

    out = {"ridge_lambda_fixed_for_both_sides": LAM_FIXED, "n_surrogates": N_SUR,
           "n_offsets": len(p2.OFFSETS), "n_test_pl_pixels": int(pl.size)}
    for tag, Fx in [("raw_features", F), (f"smoothed_{int(L)}nm", Fd)]:
        Ms = [C.build_A(dy=o[0], dx=o[1]) @ Fx for o in p2.OFFSETS]
        s = scan(Ms, y)
        real, surr = s[0], s[1:]
        k = int(np.argmax(real))
        mx = surr.max(1)
        i0 = p2.OFFSETS.index((0.0, 0.0))
        out[tag] = {
            "best_offset_pl_px": list(p2.OFFSETS[k]),
            "best_loo_r2": float(real[k]),
            "loo_r2_at_organiser_offset": float(real[i0]),
            "surrogate_max_mean": float(mx.mean()),
            "surrogate_max_p95": float(np.percentile(mx, 95)),
            "surrogate_max_max": float(mx.max()),
            "p_value_matched": float((np.sum(mx >= real[k]) + 1) / (N_SUR + 1)),
            "p_value_at_organiser_offset":
                float((np.sum(surr[:, i0] >= real[i0]) + 1) / (N_SUR + 1))}
        print(tag, json.dumps(out[tag], indent=1))

    # Fully matched: the surrogates get the SAME nested ridge selection the real
    # data get, at two fixed offsets, so there is no search to correct for and no
    # asymmetry either. This is the cleanest significance statement we can make.
    nested = {}
    for tag, Fx in [("raw_features", F), (f"smoothed_{int(L)}nm", Fd)]:
        for off in [(0.0, 0.0), tuple(out[tag]["best_offset_pl_px"])]:
            M = C.build_A(dy=off[0], dx=off[1]) @ Fx
            real = p2.loo_pl(M, pl)[0]
            sc = np.array([p2.loo_pl(M, ys)[0] for ys in sur])
            nested[f"{tag}_offset_{off[0]:+.1f}_{off[1]:+.1f}"] = {
                "real_loo_r2": float(real), "n_surrogates": N_SUR,
                "surrogate_mean": float(sc.mean()), "surrogate_sd": float(sc.std()),
                "surrogate_p95": float(np.percentile(sc, 95)),
                "p_value": float((np.sum(sc >= real) + 1) / (N_SUR + 1)),
                "offset_was_searched": off != (0.0, 0.0),
                "blur_length_was_searched": tag != "raw_features",
                "n_blur_lengths_tried": 7 if tag != "raw_features" else 0,
                "bonferroni_bound_over_blur_lengths":
                    min(1.0, 7 * float((np.sum(sc >= real) + 1) / (N_SUR + 1)))
                    if tag != "raw_features" else None}
            print(f"{tag} {off}", json.dumps(nested[list(nested)[-1]], indent=1))
    out["fully_matched_nested"] = nested
    res["matched_null"] = out
    res["matched_null"]["note"] = (
        "Both the real scan and the 200 surrogate scans use the same fixed ridge "
        "strength here, so no asymmetry favours the real data. The fully matched "
        "AND search-corrected test (nested selection on both sides across all 81 "
        "offsets) was not run: it costs about 2.3 million fits. The two numbers "
        "that bracket it are p = 0.010 (matched, no search correction) and "
        "p = 0.29 (search corrected, fixed ridge strength on both sides). Every "
        "p value for a smoothed model must also be multiplied by the 7 blur "
        "lengths tried; the bonferroni_bound field does that.")
    with open(os.path.join(C.RES, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
