"""Can the width map show real thickening and thinning? Three tests, written down beforehand.

Criteria: results/prototypes/criteria_width_map.json. Seeds fixed (7 synthetic, 0 random lines).
  python width_map_test_v1.py          -> results/prototypes/width_map_test.json, .log
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import find_membrane  # noqa: E402  (imports sklearn before torch)
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import core  # noqa: E402
import prototypes as P  # noqa: E402
import synth_image as si  # noqa: E402
import verify_core as vc  # noqa: E402
import nm_check_v1 as S  # noqa: E402

PATCHES = ((0.19, 180.0), (0.35, 75.0), (0.67, 180.0))     # centre (fraction of length), width nm
BASE, PATCH_NM, EDGE_NM = 120.0, 500.0, 100.0
OUTFILE = P.OUT / "width_map_test.json"


def log(msg):
    """time + message -> stdout and results/prototypes/width_map_test.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(P.OUT / "width_map_test.log", "a") as f:
        f.write(line + "\n")


def patched_width(s, L):
    """True SEPARATION: S(s) = 120 + Σ_k (v_k - 120) * step(s; c_k L ± 250, edge 100 nm)."""
    out = np.full(np.shape(s), BASE)
    for frac, value in PATCHES:
        c = frac * L
        out = out + (value - BASE) * si.smoothstep_on(s, c - PATCH_NM / 2, c + PATCH_NM / 2, EDGE_NM)
    return out


def known_truth():
    """T1: hit = share of patch places flagged with the right sign; false = share of flat places
    (more than 150 nm from every patch, outside gaps) flagged at all."""
    si.S_of = patched_width
    depth, texture = si.A_LINE, si.TEXT_SD
    rows = []
    for name, d, t, px in (("standard", depth, texture, 5.51), ("standard", depth, texture, 3.38),
                           ("faint lines", 25.0, texture, 5.51), ("strong texture", depth, 15.0, 5.51)):
        si.A_LINE, si.TEXT_SD = d, t
        si.rng = np.random.default_rng(7)
        truth = si.build_truth()
        img, mask = si.render(truth, px)
        r = core.measure_lines(img, px, vc.skeleton_polylines(mask))
        _, s = si.signed(truth, (r["xy"] + 0.5) * px)
        L = truth["L"]
        gap = np.array([any(a - 150 <= v <= b + 150 for a, b in truth["gaps"]) for v in s])
        f = P.width_flags(r)
        hit, n_patch, flat = 0, 0, ~gap
        for frac, value in PATCHES:
            dist = np.abs(s - frac * L)
            core_part = dist <= PATCH_NM / 2 - EDGE_NM
            flags = f["thick"] if value > BASE else f["thin"]
            hit += int((flags & core_part).sum())
            n_patch += int(core_part.sum())
            flat &= dist > PATCH_NM / 2 + 150
        false = (f["thick"] | f["thin"]) & flat
        rows.append(dict(condition=name, px_nm=px, hit=hit / n_patch, n_patch=n_patch,
                         false=float(false.sum() / flat.sum()), n_flat=int(flat.sum())))
        log(f"T1 {name} {px}: patch places flagged {rows[-1]['hit']:.2f} (n {n_patch}), "
            f"flat places flagged {rows[-1]['false']:.2f} (n {rows[-1]['n_flat']})")
    si.A_LINE, si.TEXT_SD = depth, texture
    return rows


def two_tracings():
    """T2: r = Spearman(w_doctor(q), w_auto(nearest q' within 50 nm)) over places with both."""
    rows = []
    for n in ("11", "28", "38"):
        img, _, px = S.image(n)
        a = core.measure_lines(img, px, S.expert_lines(n))
        found, _ = find_membrane.propose(img, px, n)
        b = core.measure_lines(img, px, found)
        wa, wb = P.local_width(a), P.local_width(b)
        dist, j = cKDTree(b["xy"]).query(a["xy"])
        ok = (dist * px <= 50) & ~np.isnan(wa) & ~np.isnan(wb[j])
        r = float(spearmanr(wa[ok], wb[j][ok]).statistic)
        fa, fb = P.width_flags(a, wa), P.width_flags(b, wb)
        flagged = ok & (fa["thick"] | fa["thin"])
        same = (fa["thick"] & fb["thick"][j]) | (fa["thin"] & fb["thin"][j])
        rows.append(dict(image=f"TEM {n}", r=r, n=int(ok.sum()), flagged=int(flagged.sum()),
                         same_flag_on_other=float(same[flagged].mean()) if flagged.any() else None))
        log(f"T2 TEM {n}: r {r:+.2f} over {ok.sum()} places; {flagged.sum()} flagged on the doctor's "
            f"line, {rows[-1]['same_flag_on_other']} flagged the same on the automatic one")
    return rows


def flagged_share(r):
    """(share thicker, share thinner, share without value) of all positions."""
    f = P.width_flags(r)
    return [float(f[k].mean()) for k in ("thick", "thin", "unsure")]


def random_control():
    """T3: the same shares on lines placed at random (nm_check_v1.random_lines), 3 draws each."""
    rows = []
    for n in S.TRAIN:
        img, _, px = S.image(n)
        real = core.measure_lines(img, px, S.expert_lines(n))
        templates = S.hand_like(S.expert_lines(n), px)
        rand = [flagged_share(core.measure_lines(img, px, S.random_lines(n, templates,
                np.random.default_rng([0, int(n), k])))) for k in range(3)]
        rows.append(dict(image=f"TEM {n}", doctor=flagged_share(real),
                         random=[float(v) for v in np.mean(rand, axis=0)]))
        log(f"T3 TEM {n}: doctor thick/thin/unsure {np.round(rows[-1]['doctor'], 2)}, "
            f"random {np.round(rows[-1]['random'], 2)}")
    return rows


def main():
    """Run T2, T3, then the slow T1; apply the written pass marks."""
    log(f"start window={P.WIDTH_WINDOW_NM} band={P.WIDTH_BAND}")
    out = dict(T2=two_tracings(), T3=random_control())
    out["T1"] = known_truth()
    out["T1_pass"] = all(r["hit"] >= 0.8 and r["false"] <= 0.1 for r in out["T1"]
                         if r["condition"] == "standard")
    out["T2_pass"] = sum(r["r"] >= 0.5 for r in out["T2"]) >= 2
    OUTFILE.write_text(json.dumps(out, indent=1))
    log(f"end T1_pass={out['T1_pass']} T2_pass={out['T2_pass']} -> {OUTFILE.name}")


if __name__ == "__main__":
    main()
