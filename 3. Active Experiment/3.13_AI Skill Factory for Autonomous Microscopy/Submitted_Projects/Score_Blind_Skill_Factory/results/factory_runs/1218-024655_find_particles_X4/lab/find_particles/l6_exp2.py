"""Offline test of detection variants on the saved tiles of l6_s<seed>.pkl (no twin). usage: seed variant"""
import importlib.util
import math
import pickle
import sys

import numpy as np
from scipy import ndimage as ndi

SEED = int(sys.argv[1]); VAR = sys.argv[2]
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
d = pickle.load(open(LAB + "l6_s%d.pkl" % SEED, "rb"))
spec = importlib.util.spec_from_file_location("skill_l5t3", "results/factory_runs/1218-024655_find_particles_X4/loop5/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
res = d["res"]; P = d["params"]; ox, oy = d["ox"], d["oy"]
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in res["tiles"]]
px = res["px"]; x0, y0 = res["x0y0"]
mod.K_FALLBACK = res["halo_k_nm_per_um"]
orig = mod._detect


def make(sig_s, k, close_fine, hp):
    def det(x, px_, k_=None, close_fine_=None, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
        pxn = px_ * 1e9
        s = ndi.gaussian_filter(x, sig_s)
        r = s - ndi.gaussian_filter(s, hp)
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        dev = ndi.gaussian_filter(np.abs(r), sig_s)
        edge = dev > k * sig
        fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
        yy, xx = np.mgrid[-close_coarse:close_coarse + 1, -close_coarse:close_coarse + 1]
        disk = (yy * yy + xx * xx) <= close_coarse * close_coarse
        pad = close_coarse + 1
        cf = ndi.binary_closing(np.pad(fine, pad), structure=disk)[pad:-pad, pad:-pad]
        coarse = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)
        fl, nf = ndi.label(fine); cl, nc = ndi.label(coarse)
        out = []
        if nf == 0:
            return out
        fsl = ndi.find_objects(fl); csl = ndi.find_objects(cl)
        members = {}
        for kk, sl in enumerate(fsl, start=1):
            if sl is None:
                continue
            sub = fl[sl] == kk
            c_ids = cl[sl][sub]
            c_id = int(np.bincount(c_ids).argmax()) if c_ids.size else 0
            members.setdefault(c_id, []).append(kk)
        for c_id, ks in members.items():
            if c_id > 0 and len(ks) >= 2:
                sl = csl[c_id - 1]; sub = cl[sl] == c_id
                r0, c0, area, L, W, dA, dark = mod._measure(sub, sl, r, sig, pxn)
                if dark > dark_au and dA < 150:
                    asp = L / max(W, 1e-6)
                    if asp < rod_asp:
                        out.append((r0, c0, dA, L, W, dark)); continue
            for kk in ks:
                sl = fsl[kk - 1]; sub = fl[sl] == kk
                if sub.sum() < 6:
                    continue
                r0, c0, area, L, W, dark_ = None, None, None, None, None, None
                r0, c0, area, L, W, dA, dark = mod._measure(sub, sl, r, sig, pxn)
                out.append((r0, c0, dA, L, W, dark))
        return out
    return det


cfg = {"base": (1.0, 3.0, 4, 12), "s2": (2.0, 3.0, 4, 12), "s2k25": (2.0, 2.5, 4, 12), "s15": (1.5, 3.0, 4, 12),
       "s2hp20": (2.0, 3.0, 4, 20), "s2c6": (2.0, 3.0, 6, 12)}[VAR]
mod._detect = make(*cfg)
out = mod._analyse(tiles, px, 1024, x0, y0, P["size_nm"], P["aspect"], None, 3.3, 1.0, [], True)
ps = d["particles"]
tx = np.array([p["x"] for p in ps]); ty = np.array([p["y"] for p in ps])
Dd = np.array([p["D"] for p in ps]); A = np.array([p["asp"] for p in ps])
sel = [i for i in range(len(ps)) if P["size_nm"][0] <= Dd[i] <= P["size_nm"][1] and P["aspect"][0] <= A[i] <= P["aspect"][1]
       and abs(tx[i] - ox - x0 * 1e9) <= 3000 and abs(ty[i] - oy - y0 * 1e9) <= 3000]
found = [(v[0] + ox, v[1] + oy) for v in out["positions_nm"]]
used = set(); tp = 0
for x, y in found:
    for i in sel:
        if i not in used and math.hypot(tx[i] - x, ty[i] - y) <= 0.5 * Dd[i] + 5:
            used.add(i); tp += 1; break
f1 = 2 * tp / max(len(found) + len(sel), 1)
print("seed", SEED, "variant", VAR, "true(approx window)", len(sel), "found", len(found), "matched", tp, "F1 %.3f" % f1,
      "n_detected", out["n_detected"])
