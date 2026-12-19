# Copyright 2026 the EDMORE contributors. Licensed under the Apache License, Version 2.0; text and NOTICE in third_party/EDMORE/.
# CHANGED FILE (17 Dec 2026): contains functions taken from EDMORE (https://github.com/ben-mengz/EDMORE, commit 2a342b2),
# vendor/talos-twin/tem_twin3/multiscale/engine.py and wave.py, rewritten by our team to need less memory:
# image, ctf_image, gaussian_potential and AmorphousTile.roll_to; AmorphousTile.sample is wrapped.
"""Starts the 3.13 simulator with the same physics and less peak memory (rule: at most 4 GB). Nothing in EDMORE is edited.
1. large intermediates are freed as soon as they are used, the camera grid is done in bands, no label maps are made
2. the lens function is built in place and its inputs are freed (same operations in the same order)"""
import runpy, sys
import numpy as np
import tem_twin3.multiscale.engine as E, tem_twin3.multiscale.wave as W
import math, time
def image(self, optics, centre_nm, field_nm, n=512, rot_rad=0.0, k3=0.0, ks=0.0, stage_deg=(0.0, 0.0), lod=None,
          truth=True, specimen_in=True, keep_wave=True):
    t0 = time.time()
    if not specimen_in:
        return {"image": np.ones((n, n), np.float32), "px_nm": field_nm / n, "lod": "none", "seconds": 0.0}
    self.last = {}
    win, lod, px = self.plan(optics, field_nm, n, rot_rad, k3, ks, lod, stage_deg)
    ctx = E.RenderContext(optics, centre_nm, win, px, lod, stage_deg, seed=self.specimen.seed, truth=True, atom_budget=self.atom_budget)
    r = self.specimen.render_window(ctx)
    psi, inc, obj = r["psi"], r["inc"], r["objects"]; del r; ctx._xs = None; ctx._cache = {}      # label maps are not used by the skills or the scorer
    zg = ctx.height_gradient(); I = E.ctf_image_tilted(psi, win, optics, inc, zg); del psi, inc
    I = E._box(I, px / win.d); c = (np.arange(n) - (n - 1) / 2) * px; x0 = -(win.n - 1) / 2 * win.d; img = np.empty((n, n), np.float32)
    cr_, sr_ = math.cos(rot_rad), math.sin(rot_rad)
    for a in range(0, n, 256):                                                                  # the camera grid in bands of rows
        SX, SY = np.meshgrid(c, -c[a:a + 256])
        if k3 or ks:
            r2 = (SX * SX + SY * SY) / (field_nm / 2) ** 2; f, sp = 1 + k3 * r2, ks * r2
            SX, SY = f * (SX * np.cos(sp) - SY * np.sin(sp)), f * (SX * np.sin(sp) + SY * np.cos(sp))
        XB, YB = SX * cr_ - SY * sr_, SX * sr_ + SY * cr_
        img[a:a + 256] = E._bilinear(I, (XB - x0) / win.d, (YB - x0) / win.d).astype(np.float32)
    out = {"image": img, "px_nm": px, "lod": lod, "window": repr(win), "window_nm": win.side, "seconds": round(time.time() - t0, 3),
           "defocus_gradient_nm_per_nm": [round(zg[0], 6), round(zg[1], 6)]}
    if truth: out["objects"] = E._objects_summary(obj, ctx, field_nm)
    self.last = {"window": win, "lod": lod, "ctx": ctx}; ctx._xs = None; ctx._cache = {}
    return out
def ctf_image(psi, win, optics, incoherent=None):
    o = optics; lam = o["lam_nm"]; KX, KY = win.kgrid(); x, env = W.chi_env(KX, KY, o); ap = None
    if o.get("obj_in"):
        off = np.array(o.get("obj_off_mrad", [0, 0])) - np.array(o.get("tau_mrad", [0, 0])); r = o.get("obj_r_mrad", 10.0)
        ap = ((KX * lam * 1e3 - off[0]) ** 2 + (KY * lam * 1e3 - off[1]) ** 2) <= r * r
    del KX, KY
    H = -1j * x; del x
    np.exp(H, out=H); H *= env; del env
    if ap is not None: H *= ap; del ap
    H = W.fft2(psi) * H
    H = W.ifft2(H)
    img = np.abs(H) ** 2; del H
    if incoherent is not None: img = img + incoherent
    return img.astype(np.float32)
def gaussian_potential(mat, n, d, t, seed=0, L=None):
    kc, S = W.reference_spectrum(mat); L = n * d if L is None else L; kf = np.fft.fftfreq(n, d)
    base = int(W.fl.hash_u64(seed, W.fl.str_key(mat.name), int(round(L * 1000)))); Z = np.empty((n, n), np.complex128)
    for a in range(0, n, 256):                                                                  # coefficients in bands of rows
        KX, KY = np.meshgrid(kf, kf[a:a + 256]); Pk = np.interp(np.hypot(KX, KY), kc, S, right=0.0) * t / (d * d)
        if a == 0: Pk[0, 0] = 0.0
        zr, zi = W.fl.normal_pair(base, np.rint(KX * L).astype(np.int64), np.rint(KY * L).astype(np.int64))
        Z[a:a + 256] = (zr + 1j * zi) / math.sqrt(2) * np.sqrt(Pk) * n
    Z = W._fft.ifft2(Z, overwrite_x=True, **W._KW); V = np.empty((n, n), np.float32)
    for a in range(0, n, 256): V[a:a + 256] = np.real(Z[a:a + 256]) * math.sqrt(2) + mat.V0 * t
    return V
def roll_to(self, win):
    if abs(win.d - self.d) > 1e-9 * self.d:
        X, Y = win.mesh(); return self.sample(X, Y)
    sx, sy = (win.cx - (win.n - 1) / 2 * win.d) / self.d, (win.cy - (win.n - 1) / 2 * win.d) / self.d
    ix, iy = int(math.floor(sx)), int(math.floor(sy)); fx, fy = sx - ix, sy - iy
    D = np.roll(np.roll(self.dV, -ix, axis=1), -iy, axis=0)
    if fx > 1e-6 or fy > 1e-6:
        k = np.fft.fftfreq(self.n); F = W.fft2(D); del D; P = np.empty(F.shape, np.complex128)
        for a in range(0, self.n, 256): P[a:a + 256] = F[a:a + 256] * np.exp(2j * math.pi * (k[None, :] * fx + k[a:a + 256, None] * fy))
        del F; P = W._fft.ifft2(P, overwrite_x=True, **W._KW); D = np.real(P).astype(np.float32); del P
    reps = int(math.ceil(win.n / self.n))
    if reps > 1: D = np.tile(D, (reps, reps))
    return D[:win.n, :win.n].copy()
_sample = W.AmorphousTile.sample
def sample(self, x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim < 2 or x.shape != y.shape or len(x) <= 256: return _sample(self, x, y)
    out = np.empty(x.shape, np.float64)
    for a in range(0, len(x), 256): out[a:a + 256] = _sample(self, x[a:a + 256], y[a:a + 256])
    return out
def patch():
    W.AmorphousTile.sample = sample
    W.gaussian_potential = gaussian_potential; W.AmorphousTile.roll_to = roll_to
    import tem_twin3.multiscale.components as C; C._TILES.maxsize = 3
    E.Engine.image = image; W.ctf_image = ctf_image; E.ctf_image = ctf_image
if __name__ == "__main__":
    patch(); sys.argv[0] = "tem_twin3"; runpy.run_module("tem_twin3", run_name="__main__", alter_sys=True)
