"""Development test on training patches: which correction of the film wave brings the image to the reference?
try_film.py SPECIMEN FIRST_FILE NFILES  (own training data only; NOMAD test frames are not touched)"""
import json, sys, math
from pathlib import Path
import numpy as np, scipy.fft as sf
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "unet"), str(W)]
from mlm3 import hrtem_desc as hd
import hkgen as G, hkphys as P, resbase
from tem_twin3.multiscale.wave import reference_spectrum
D = G.D
_S = {}
def spectrum(mat):
    if mat.name not in _S: _S[mat.name] = reference_spectrum(mat)
    return _S[mat.name]
_H = {}
def high_tile(mat, t0, dt):
    """Random texture above the Nyquist frequency of the mesoscale tile, with the spectrum of the material."""
    k = (mat.name, round(t0, 3))
    if k not in _H:
        n = int(round(G.TILE / D)); f = np.fft.fftfreq(n, D); kx, ky = f[None, :], f[:, None]; kc, S = spectrum(mat)
        A = np.sqrt(np.interp(np.hypot(kx, ky), kc, S, right=0.0) * t0) / D * (np.maximum(abs(kx), abs(ky)) > 0.5 / dt)
        _H[k] = sf.ifft2(sf.fft2(np.random.default_rng(1).standard_normal((n, n))) * A).real.astype(np.float32)
    return _H[k]
def raw_dV(q, mw):
    F, inc = mw.load(q.source); fw = q.fw; a = np.abs(F); t = np.clip(-2 * np.log(np.maximum(a, .6)) / fw.mu0, 0, None)
    ph = np.angle(F * np.exp(-1j * fw.sigma * fw.mat.V0 * t)); return np.where(t > .5, ph / (fw.sigma * np.sqrt(np.maximum(t, .5) / fw.t0)), 0), np.abs(ph).max()
def grid(mw):
    L = 4.0
    while L < mw.n0 * mw.d0: L *= 2
    return L / P.good_size(L / mw.d0)
def undo(mw, c0, x, lam=1e-5):
    """Matrix from the samples along one axis (bilinear in the tile grid) to the positions x."""
    dt = grid(mw); X = c0 + (np.arange(mw.n0) - (mw.n0 - 1) / 2) * mw.d0; f = X / dt; i = np.floor(f).astype(int); a = f - i; j0 = i[0]; m = i[-1] - j0 + 2
    B = np.zeros((mw.n0, m)); r = np.arange(mw.n0); B[r, i - j0] = 1 - a; B[r, i - j0 + 1] += a
    R = np.linalg.solve(B.T @ B + lam * np.eye(m), B.T); return P.sinc_matrix(x, j0 * dt, dt, m) @ R
def undo_prior(mw, c0, x, mat, eps=1e-7, p=1.0):
    """The same with the spectrum of the material as prior: what the samples do not fix stays small at high frequency."""
    dt = grid(mw); X = c0 + (np.arange(mw.n0) - (mw.n0 - 1) / 2) * mw.d0; f = X / dt; i = np.floor(f).astype(int); a = f - i; j0 = i[0]; m = i[-1] - j0 + 2
    B = np.zeros((mw.n0, m)); r = np.arange(mw.n0); B[r, i - j0] = 1 - a; B[r, i - j0 + 1] += a
    k = np.fft.rfftfreq(4 * m, dt); kc, S = spectrum(mat); s = np.interp(k, kc, S) ** p; s /= s.max(); g = np.fft.irfft(s)[:m]; C = g[np.abs(np.arange(m)[:, None] - np.arange(m)[None])]
    R = C @ B.T @ np.linalg.inv(B @ C @ B.T + eps * g[0] * np.eye(mw.n0)); return P.sinc_matrix(x, j0 * dt, dt, m) @ R
name, first, nf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = []
for f in sorted((Path("data/train")).glob(name + "_????.npz"))[first:first + nf]:
    z = np.load(f); m = json.loads(str(z["meta"])); d = hd.frame_description(m["sample"], m["x"], m["y"], specimen_seed=m["seed"], defocus_nm=float(z["df"])); q = resbase.Field(d); fw = q.fw
    for p, (i0, j0) in list(enumerate(z["pos"]))[:3]:
        G.TEXTURE = "meso"; y = z["img"][p].astype(float); c, n = hd.patch_centre(d, int(i0), int(j0), 256), q.nw; mw, dV, inc0 = q.meso(int(i0) + 128, int(j0) + 128)
        raw, pmax = raw_dV(q, mw); dt = grid(mw); x = (np.arange(n) - (n - 1) / 2) * D
        new = undo(mw, mw.c[1], c[1] + x) @ raw @ undo(mw, mw.c[0], c[0] + x).T
        H = G.texture_window(high_tile(fw.mat, fw.t0, dt), c, n); mu = fw.sigma ** 2 * high_tile(fw.mat, fw.t0, dt).var() / fw.t0
        ctx = G.geometry(q.sp, q.optics, c, n, q.px); t = np.clip(G.film_thickness(q.film, ctx), 0, None); old = mw.to(dV, c, n)
        T0 = G.texture_tile(fw.mat, fw.t0, fw.seed, fw.cryst); ff = np.abs(np.fft.fftfreq(T0.shape[0], D)) <= 0.5 / dt; low = G.texture_window(sf.ifft2(sf.fft2(T0) * ff[None] * ff[:, None]).real.astype(np.float32), c, n)
        def image(v, dmu=0.0):
            psi = np.exp(1j * fw.sigma * (fw.mat.V0 * t + np.sqrt(t / fw.t0) * v) - 0.5 * (fw.mu + dmu) * t).astype(np.complex64); inc = np.zeros((n, n), np.float32) if inc0 is None else mw.to(inc0, c, n).astype(np.float32)
            if q.parts is not None: h = n * D / 2; bg, att = np.zeros((n, n), np.float32), np.abs(psi) ** 2; G.add_particles(q.pw, psi, bg, c, n, q.parts.in_rect(c[0] - h, c[1] - h, c[0] + h, c[1] + h), q.px); inc = inc + bg * att
            return P.camera(q.lens.image(psi, D, inc), D, 256, q.px)
        pr = {(e, p): undo_prior(mw, mw.c[1], c[1] + x, fw.mat, e, p) @ raw @ undo_prior(mw, mw.c[0], c[0] + x, fw.mat, e, p).T for e, p in ((1e-7, 1.0), (1e-5, 1.0), (1e-6, 2.0))}
        seed = G.texture_window(G.texture_tile(fw.mat, fw.t0, fw.seed, fw.cryst), c, n)
        I = dict(old=image(old), old_mu=image(old, mu), undo=image(new), undo_mu=image(new, mu), undo_fill=image(new + H), **{"prior%g_%g" % k: image(v, mu) for k, v in pr.items()}, limit=image(low, mu), limit_fill=image(low + H), seed=image(seed)); row = []
        for v in I.values():
            s = [np.exp(-np.mean(np.abs(np.log((hd._radial_power(v[a:a + 128, b:b + 128], q.px, 5.718) + 1e-12) / (hd._radial_power(y[a:a + 128, b:b + 128], q.px, 5.718) + 1e-12))))) for a in (0, 128) for b in (0, 128)]
            row += [(v - y).std() / y.std(), np.mean(s)]
        R.append(row); print(f.stem, p, "t %.1f nm t0 %.1f %s atoms %s dt/d0 %.5f max phase %.2f dmu/mu %.3f" % (np.median(t), fw.t0, fw.mat.name, fw.mat.n_total * G.TILE ** 2 * fw.t0 <= 2e6, dt / mw.d0, pmax, mu / fw.mu), " ".join("%s %.3f/%.3f" % (k, *row[2 * i:2 * i + 2]) for i, k in enumerate(I)), flush=True)
R = np.mean(R, 0); print("MEAN %-22s (error / power similarity) " % name, "  ".join("%s %.3f/%.3f" % (k, *R[2 * i:2 * i + 2]) for i, k in enumerate(I)))
