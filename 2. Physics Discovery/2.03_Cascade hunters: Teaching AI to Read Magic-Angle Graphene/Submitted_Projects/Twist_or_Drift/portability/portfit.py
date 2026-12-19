"""Solver-direction projection fit (partial-correlation misfit) for the portability study.

Same nuisance search, top-k selection and block bootstrap as the sealed real-scan estimator (chreal.engine /
chreal.realfit, imported unchanged). The only change: in every gate column a set of solver-difference spectra

    d_k(nu, w) = S_k(reference material) - S_IPT(reference material),   k in a chosen subset of {CT-QMC, HF, HF2}

is rendered with the same broadening and energy shift as the candidate template and projected out of BOTH the measured
column and the template, together with the polynomial background. The misfit of a column is

    1 - max(0, rho_partial)^2,   rho_partial = corr(x_perp, t_perp)

With no directions the arithmetic is that of chreal.engine._fit_cascade (parity is checked by `run.py check`).
A matched placebo uses the same fields mirrored in energy, d_k(nu, -w): identical norms and smoothness, wrong
filling association (by particle-hole symmetry it is the solver difference of filling -nu).
"""
import numpy as np
from chreal.engine import nearest_index, prep_maps


def interp_rows(nu_src, A, nu_dst):
    """Linear interpolation of spectra along the filling axis (constant beyond the ends)."""
    nu_src = np.asarray(nu_src, float)
    x = np.clip(np.asarray(nu_dst, float), nu_src[0], nu_src[-1])
    hi = np.clip(np.searchsorted(nu_src, x), 1, len(nu_src) - 1)
    lo = hi - 1
    f = (x - nu_src[lo]) / (nu_src[hi] - nu_src[lo])
    return A[lo] * (1.0 - f)[:, None] + A[hi] * f[:, None]


class Directions:
    """Solver-difference fields at the reference material, on the filling rows of a library item.

    members: list of (index in `ref`, kind) with kind "fc" (A_f and A_c available: difference taken with the same
    conduction weight as the template variant) or "total" (CT-QMC: total weight only; difference with the IPT total
    after matching the row integral over |w| <= 75 meV). `k_ipt` is the matched IPT (LMF) run of the same material.
    """

    def __init__(self, ref, k_ipt, members, T_K, V_mod, mirror=False, win=75.0):
        self.ref, self.k_ipt, self.members = ref, k_ipt, list(members)
        self.T_K, self.V_mod, self.mirror, self.win = T_K, V_mod, mirror, win
        self.cache, self.raw = {}, {}

    def _rows(self, k, sE, r):
        key = (k, sE, r)
        if key not in self.raw:
            self.raw[key] = self.ref.rows(k, self.T_K, self.V_mod, sE, r)
        return self.raw[key]

    def __call__(self, nu, sE, r):
        key = (np.ascontiguousarray(nu, dtype='<f8').tobytes(), float(sE), float(r))
        if key in self.cache:
            return self.cache[key]
        ref, out = self.ref, []
        nu_i = ref.items[self.k_ipt]["nu"]
        for k, kind in self.members:
            nu_k = ref.items[k]["nu"]
            if kind == "fc":
                d = interp_rows(nu_k, self._rows(k, sE, r), nu) - interp_rows(nu_i, self._rows(self.k_ipt, sE, r), nu)
            else:
                A = interp_rows(nu_k, self._rows(k, sE, 0.0), nu)
                B = interp_rows(nu_i, self._rows(self.k_ipt, sE, 1.0), nu)
                sel = np.abs(ref.w) <= self.win
                s = B[:, sel].sum(1) / np.maximum(A[:, sel].sum(1), 1e-30)
                d = A * s[:, None] - B
            out.append(np.ascontiguousarray(d[:, ::-1]) if self.mirror else d)
        self.cache[key] = out
        return out


def shift_project(xp, rows, w0, dw, nu, bias, shifts, Q):
    """Shifted, background-projected spectra, not normalised: (n_shift, n_rows, n_bias). Same interpolation as
    chreal.engine._theory_tensor."""
    sh = shifts[:, 0:1] + shifts[:, 1:2] * nu[None, :]
    pos = (bias[None, None, :] - sh[:, :, None] - w0) / dw
    i0 = xp.clip(xp.floor(pos), 0, rows.shape[1] - 2).astype(xp.int32)
    f = xp.clip(pos - i0, 0.0, 1.0).astype(rows.dtype)
    r = xp.arange(rows.shape[0], dtype=xp.int32)[None, :, None]
    T = rows[r, i0] * (1 - f) + rows[r, i0 + 1] * f
    return T - xp.matmul(xp.matmul(T, Q), Q.T)


def partial_misfit(xp, dtype, X2, T, Ds):
    """Misfit matrix (n_map*n_col, n_shift*n_rows) of unit-norm data columns X2 against templates T (n_shift, n_rows,
    n_bias) with the direction fields Ds (same shape each) projected out of both."""
    n_bias = T.shape[2]
    if not Ds:
        n = xp.sqrt((T * T).sum(axis=2, keepdims=True))
        That = (T / xp.where(n > 1e-20, n, 1.0)).reshape(-1, n_bias)
        return 1.0 - xp.clip(xp.matmul(X2, That.T), 0.0, None) ** 2
    f8 = xp.float64
    U = []
    for D in Ds:                                             # Gram-Schmidt in float64, per (shift, row)
        D = D.astype(f8)
        n0 = xp.sqrt((D * D).sum(axis=2, keepdims=True))
        v = D
        for u in U:
            v = v - (v * u).sum(axis=2, keepdims=True) * u
        n1 = xp.sqrt((v * v).sum(axis=2, keepdims=True))
        ok = (n0 > 1e-12) & (n1 > 1e-4 * n0)
        U.append(xp.where(ok, v / xp.where(ok, n1, 1.0), 0.0))
    T8 = T.astype(f8)
    t = T8
    for u in U:
        t = t - (t * u).sum(axis=2, keepdims=True) * u
    nT = xp.sqrt((T8 * T8).sum(axis=2, keepdims=True))
    nt = xp.sqrt((t * t).sum(axis=2, keepdims=True))
    ok = (nT > 1e-20) & (nt > 1e-4 * nT)
    That = xp.where(ok, t / xp.where(ok, nt, 1.0), 0.0).astype(dtype).reshape(-1, n_bias)
    num = xp.clip(xp.matmul(X2, That.T), 0.0, None) ** 2
    s = None
    for u in U:
        g = xp.matmul(X2, u.astype(dtype).reshape(-1, n_bias).T) ** 2
        s = g if s is None else s + g
    den = xp.clip(1.0 - s, 1e-6, None)                       # variance of the column not along the directions
    return 1.0 - xp.clip(num / den, None, 1.0)


def _fit_cascade_proj(xp, dtype, lib, k, S, Xh, topk, dirs, gather_bytes=2 ** 29):
    """chreal.engine._fit_cascade with the partial-correlation misfit. Returns tk_tot (n_map, K), tk_cfg (n_map, K, 3)
    [variant, gate map, shift], tk_col (n_map, K, n_col)."""
    it = lib.items[k]
    nu = it["nu"]
    n_map, n_col, n_bias = Xh.shape
    n_shift, n_rows = len(S.shifts), len(nu)
    IDX = xp.asarray(nearest_index(nu, S.nu_cols))
    cols = xp.arange(n_col, dtype=xp.int32)[None, :]
    nu_d, bias_d = xp.asarray(nu, dtype), xp.asarray(S.bias, dtype)
    sh_d, Q_d = xp.asarray(S.shifts, dtype), xp.asarray(S.Q, dtype)
    X2 = Xh.reshape(n_map * n_col, n_bias)
    cand_tot, cand_cfg, cand_col = [], [], []
    for v, (sE, r) in enumerate(S.variants):
        rows = xp.asarray(lib.rows(k, S.T_K, S.V_mod, sE, r), dtype)
        T = shift_project(xp, rows, dtype(lib.w0), dtype(lib.dw), nu_d, bias_d, sh_d, Q_d)
        Ds = [] if dirs is None else [shift_project(xp, xp.asarray(d, dtype), dtype(lib.w0), dtype(lib.dw), nu_d, bias_d,
                                                    sh_d, Q_d) for d in dirs(nu, sE, r)]
        M = partial_misfit(xp, dtype, X2, T, Ds).reshape(n_map, n_col, n_shift, n_rows).transpose(0, 1, 3, 2)
        del T, Ds
        tot_v, cfg_v, col_v = [], [], []
        if n_map == 1:
            for b in range(n_map):
                tot = M[b][cols, IDX].sum(axis=1) / n_col
                flat = tot.ravel()
                kk = min(topk, flat.size)
                order = xp.argsort(flat)[:kk]
                g, s = order // n_shift, order % n_shift
                tot_v.append(flat[order]); cfg_v.append(xp.stack([g, s], 1))
                col_v.append(M[b][cols, IDX[g], s[:, None]])
            tot_v = xp.stack(tot_v); cfg_v = xp.stack(cfg_v); col_v = xp.stack(col_v)
        else:
            chunk = max(1, int(gather_bytes // (len(S.maps) * n_col * n_shift * np.dtype(dtype).itemsize)))
            for lo in range(0, n_map, chunk):
                Mb = M[lo:lo + chunk]
                tot = Mb[:, cols, IDX].sum(axis=2) / n_col
                flat = tot.reshape(tot.shape[0], -1)
                kk = min(topk, flat.shape[1])
                order = xp.argsort(flat, axis=1)[:, :kk]
                g, s = order // n_shift, order % n_shift
                bi = xp.arange(Mb.shape[0])[:, None, None]
                tot_v.append(xp.take_along_axis(flat, order, 1)); cfg_v.append(xp.stack([g, s], 2))
                col_v.append(Mb[bi, cols[None], IDX[g], s[:, :, None]])
            tot_v = xp.concatenate(tot_v); cfg_v = xp.concatenate(cfg_v); col_v = xp.concatenate(col_v)
        if xp is not np:
            tot_v, cfg_v, col_v = tot_v.get(), cfg_v.get(), col_v.get()
        cand_tot.append(tot_v); cand_col.append(col_v)
        cand_cfg.append(np.concatenate([np.full(cfg_v.shape[:2] + (1,), v, np.int64), cfg_v], 2))
        del M
    cand_tot = np.concatenate(cand_tot, 1); cand_cfg = np.concatenate(cand_cfg, 1); cand_col = np.concatenate(cand_col, 1)
    order = np.argsort(cand_tot, axis=1, kind="stable")[:, :topk]
    take = lambda a: np.take_along_axis(a, order.reshape(order.shape + (1,) * (a.ndim - 2)), 1)
    return dict(tk_tot=take(cand_tot), tk_cfg=take(cand_cfg), tk_col=take(cand_col).astype(np.float32))


def fit_proj(lib, S, X, dirs=None, device=1, dtype=None, topk=16, items=None):
    """Fit maps X (n_map, n_bias, n_col) [or one map] against library items on one GPU (device id) or NumPy (None).
    Returns tk_tot (n_cas, n_map, K), tk_cfg (n_cas, n_map, K, 3), tk_col (n_cas, n_map, K, n_col)."""
    X = np.asarray(X, float)
    X = X[None] if X.ndim == 2 else X
    Xh = prep_maps(X, S.Q)
    items = list(range(len(lib))) if items is None else list(items)
    if device is None:
        dt = dtype or np.float64
        res = [_fit_cascade_proj(np, dt, lib, k, S, np.asarray(Xh, dt), topk, dirs) for k in items]
    else:
        import cupy as cp
        dt = dtype or np.float32
        with cp.cuda.Device(device):
            Xd = cp.asarray(Xh, dt)
            res = []
            for k in items:
                res.append(_fit_cascade_proj(cp, dt, lib, k, S, Xd, topk, dirs))
                cp.get_default_memory_pool().free_all_blocks()
    out = {key: np.stack([r[key] for r in res]) for key in res[0]}
    out["items"] = np.array(items)
    return out


def joint_bootstrap(tks, labs, labels, n_boot, seed):
    """Shared material, separate instruments: each scan re-selects its own nuisance configuration (min over its top-k)
    in every resample of its own filling blocks; the per-scan mean misfits are added with equal weight per scan."""
    rng = np.random.default_rng(seed)
    tot = 0.0
    for tk, lab in zip(tks, labs):
        n_cas, K, n_col = tk.shape
        nb = int(lab.max()) + 1
        onehot = np.zeros((nb, n_col)); onehot[lab, np.arange(n_col)] = 1.0
        Sb = np.einsum("bj,ckj->ckb", onehot, tk.astype(float))
        size = onehot.sum(1)
        draw = rng.integers(0, nb, size=(n_boot, nb))
        counts = np.zeros((n_boot, nb)); np.add.at(counts, (np.arange(n_boot)[:, None], draw), 1.0)
        tot = tot + np.einsum("rb,ckb->rck", counts, Sb).min(axis=2) / (counts @ size)[:, None]
    win = tot.argmin(axis=1)
    freq = np.bincount(win, minlength=tot.shape[1]) / n_boot
    mean = freq @ labels
    sd = np.sqrt(np.maximum(freq @ (labels - mean) ** 2, 0.0))
    return dict(mean=mean.tolist(), sd_boot=sd.tolist(), mode_freq=float(freq.max()))
