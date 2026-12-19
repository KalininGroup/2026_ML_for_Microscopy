"""Depth scan: how does the 3D match change with depth alone?

For every high-mag tomogram the fitted pose (angles, scale, in-plane position) is held fixed and
only the depth (medium-mag z of the box centre) is scanned. At each depth:

  ncc_ov   plain NCC over the voxels inside the medium volume (what the pipeline scores; a box
           allowed to hang out of the volume by up to 40%)
  ncc_pad  the same, but voxels outside the volume count as no match:
           ncc_ov * sqrt(template energy inside / total)
  ngf_ov / ngf_pad   normalised gradient fields, likewise (outside = 0)
  j_pad    0.5 z(ncc_pad) + 0.5 z(ngf_pad), z-scored with the pipeline's off-target calibration
  frac     fraction of the box inside the volume

Extra pose hypotheses (e.g. the other depth solution of ts_005 / ts_010 from another run) are
scanned too when their depth differs by more than 4 voxels. Also stores the structure-vs-depth
profiles (per-slice std of the band-passed volumes). Writes depth_scan.json and a figure.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.ndimage import binary_erosion

from hackathon_alignment.align import (_calibrate, _sample, bandpass, downsample, ngf_similarity, ncc,
                                       standardize, voxel_size_zyx)
from hackathon_alignment.utils import get_mrc_stack


def key(path):
    return os.path.basename(path).rsplit(".", 1)[0]


def tid(k):
    return k.split("_ts_")[1][:3]


def pose(M, scale, c):
    A = M[:3, :3] @ np.diag(1.0 / scale)
    T = M[:3, 3] + A @ c
    return A, T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low", required=True)
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--results", required=True, help="final joint-fit results.json")
    p.add_argument("--alt", nargs="*", default=[], help="other results.json with alternative poses")
    p.add_argument("--zmin", type=float, default=-6.0)
    p.add_argument("--zmax", type=float, default=42.0)
    p.add_argument("--step", type=float, default=0.5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    final = json.load(open(a.results))
    alts = {}
    for f in a.alt:
        if os.path.exists(f):
            alts[f] = json.load(open(f))
    low = get_mrc_stack(a.low)
    v_low = voxel_size_zyx(a.low)
    out = {}
    for hp in sorted(a.high):
        k = key(hp)
        if k not in final:
            continue
        scale = voxel_size_zyx(hp) / v_low
        high = np.asarray(get_mrc_stack(hp), np.float32)
        tmpl_raw = downsample(high, scale)
        tm = standardize(bandpass(tmpl_raw, 1.0, 10.0))
        c = (np.asarray(tm.shape, float) - 1) / 2
        e_t = float((tm * tm).sum())

        hyps = [("final", np.array(final[k]["matrix"]))]
        for f, r in alts.items():
            if k in r:
                M = np.array(r[k]["matrix"])
                zc = (M @ np.r_[(np.asarray(high.shape) - 1) / 2, 1])[0]
                if all(abs(zc - (H @ np.r_[(np.asarray(high.shape) - 1) / 2, 1])[0]) > 4 for _, H in hyps):
                    hyps.append((os.path.basename(os.path.dirname(f)), M))

        A0, T0 = pose(hyps[0][1], scale, c)
        half = int(np.ceil(np.hypot(*tm.shape[1:]) / 2)) + 8
        cy, cx = T0[1], T0[2]
        y0, x0 = max(0, int(cy) - half), max(0, int(cx) - half)
        y1, x1 = min(low.shape[1], int(cy) + half + 1), min(low.shape[2], int(cx) + half + 1)
        crop = np.asarray(low[:, y0:y1, x0:x1], np.float32)
        origin = np.array([0.0, y0, x0])
        vol = standardize(bandpass(crop, 1.0, 10.0))
        rng = np.random.default_rng(0)
        obj = _calibrate(vol, tm, A0, T0 - origin, c, 0.5, rng)
        _, mn, sn, mg, sg = obj

        # structure profiles: medium inside the footprint, template per slice
        r = tm.shape[1] // 2
        fy0, fy1 = int(cy - y0 - r), int(cy - y0 + r)
        fx0, fx1 = int(cx - x0 - r), int(cx - x0 + r)
        prof_low = vol[:, max(0, fy0):fy1, max(0, fx0):fx1].std(axis=(1, 2)).tolist()
        prof_high = tm.std(axis=(1, 2)).tolist()

        zs = np.arange(a.zmin, a.zmax + 1e-9, a.step)
        rec = {"label": final[k]["reliability"], "ncc_final": final[k]["ncc"], "prof_low": prof_low,
               "prof_high": prof_high, "calibration": list(obj), "hyps": {}}
        for name, M in hyps:
            A, T = pose(M, scale, c)
            curves = {q: [] for q in ("ncc_ov", "ncc_pad", "ngf_ov", "ngf_pad", "j_ov", "j_pad", "frac")}
            for z in zs:
                Tz = T.copy()
                Tz[0] = z
                v = _sample(vol, A, Tz - origin, c, tm.shape)
                m = np.isfinite(v)
                frac = float(m.mean())
                curves["frac"].append(frac)
                if frac < 0.2:
                    for q in curves:
                        if q != "frac":
                            curves[q].append(None)
                    continue
                n_ov = ncc(v[m], tm[m])
                g_ov = ngf_similarity(np.where(m, v, 0), tm, binary_erosion(m, iterations=1))
                n_pad = n_ov * np.sqrt(float((tm[m] ** 2).sum()) / e_t)
                g_pad = g_ov * frac
                curves["ncc_ov"].append(n_ov)
                curves["ncc_pad"].append(n_pad)
                curves["ngf_ov"].append(g_ov)
                curves["ngf_pad"].append(g_pad)
                curves["j_ov"].append(0.5 * (n_ov - mn) / sn + 0.5 * (g_ov - mg) / sg)
                curves["j_pad"].append(0.5 * (n_pad - mn) / sn + 0.5 * (g_pad - mg) / sg)
            rec["hyps"][name] = {"z_fit": float(T[0]), "curves": curves}
        rec["z"] = zs.tolist()
        out[k] = rec
        msg = " | ".join(f"{n}: z_fit {h['z_fit']:.1f}" for n, h in rec["hyps"].items())
        print(f"{tid(k)} {rec['label']:10s} {msg}", flush=True)
    json.dump(out, open(os.path.join(a.out, "depth_scan.json"), "w"))
    print("wrote", os.path.join(a.out, "depth_scan.json"))


if __name__ == "__main__":
    main()
