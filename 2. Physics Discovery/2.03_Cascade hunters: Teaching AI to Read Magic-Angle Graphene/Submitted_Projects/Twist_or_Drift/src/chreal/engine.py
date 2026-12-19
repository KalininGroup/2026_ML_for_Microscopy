"""Batched nuisance search: every library cascade against one or many maps, on CPU (NumPy float64) or GPUs (CuPy).

Misfit of a map against a cascade under one instrument configuration:

    m = mean over gate columns j of  1 - max(0, rho_j)^2

where rho_j is the Pearson-type correlation between the measured spectrum of column j and the theory spectrum of the
filling that the gate map assigns to it, after projecting a polynomial background (degree `poly_deg`) out of both.
It is the unexplained variance fraction of a least-squares fit with a free non-negative scale and a free smooth
background per column, so setpoint normalisation, tip-height jitter and slow tip backgrounds cannot drive the fit.

Nuisance grid (all searched exhaustively, per cascade):
  shape variants   extra Gaussian broadening sigma_E x c-electron weight r_cf   (thermal + lock-in fixed by the panel)
  energy shifts    bias offset dE0 x tip gating gamma (shift = dE0 + gamma * nu)
  gate maps        charge-neutrality offset V_cnp x lever arm dV_per_nu          (nearest theory filling per column)

The same code path runs on NumPy and CuPy; `fit_maps` splits the cascades over devices with one thread per GPU.
"""
import itertools
import queue
import threading
import time
import numpy as np


def poly_basis(bias, deg):
    v = (bias - bias.mean()) / (np.ptp(bias) / 2.0)
    q, _ = np.linalg.qr(np.vander(v, deg + 1, increasing=True))
    return q                                                    # (n_bias, deg + 1), orthonormal columns


def prep_maps(X, Q):
    """X (n_map, n_bias, n_col) -> background-projected, unit-norm columns (n_map, n_col, n_bias), float64."""
    X = np.asarray(X, float)
    Xp = X - np.einsum("vp,pmc->mvc", Q, np.einsum("vp,mvc->pmc", Q, X))
    n = np.linalg.norm(Xp, axis=1, keepdims=True)
    return np.ascontiguousarray(np.swapaxes(Xp / np.where(n > 0, n, 1.0), 1, 2))


def nearest_index(nu_grid, nu):
    """Nearest theory filling (ties to the lower index, as np.argmin in the public generator), clipped to the grid."""
    x = np.clip(nu, nu_grid[0], nu_grid[-1])
    hi = np.clip(np.searchsorted(nu_grid, x), 1, len(nu_grid) - 1)
    lo = hi - 1
    return np.where(np.abs(nu_grid[hi] - x) < np.abs(x - nu_grid[lo]), hi, lo).astype(np.int32)


class Search:
    """Geometry + nuisance grid of one panel (shared by all maps recorded on that grid)."""

    def __init__(self, bias, gate, V_cnp, dV, T_K, V_mod, sigma_E=(0.0, 1.0, 2.0, 4.0), r_cf=(0.0, 0.15, 0.3),
                 dE0=np.arange(-3.0, 3.01, 0.5), gamma=np.arange(-1.0, 1.01, 0.25),
                 dVcnp=np.arange(-2.0, 2.01, 0.25), dV_rel=np.arange(-0.08, 0.0801, 0.01), poly_deg=1):
        self.bias = np.asarray(bias, float); self.gate = np.asarray(gate, float)
        self.T_K, self.V_mod, self.poly_deg = float(T_K), float(V_mod), int(poly_deg)
        self.variants = list(itertools.product(sigma_E, r_cf))                        # (sigma_E, r_cf)
        self.shifts = np.array(list(itertools.product(dE0, gamma)), float)            # (n_shift, 2)
        self.maps = np.array([(V_cnp + a, dV * (1 + b)) for a in dVcnp for b in dV_rel], float)   # (n_maps, 2)
        self.Q = poly_basis(self.bias, poly_deg)
        self.nu_cols = (self.gate[None, :] - self.maps[:, :1]) / self.maps[:, 1:]     # (n_maps, n_col)

    def describe(self):
        return dict(n_bias=len(self.bias), n_col=len(self.gate), n_variants=len(self.variants),
                    n_shifts=len(self.shifts), n_gate_maps=len(self.maps), poly_deg=self.poly_deg,
                    T_K=self.T_K, V_mod=self.V_mod)


def _theory_tensor(xp, rows, w0, dw, nu, bias, shifts, Q):
    """Shifted, background-projected, unit-norm theory spectra: (n_shift * n_rows, n_bias)."""
    sh = shifts[:, 0:1] + shifts[:, 1:2] * nu[None, :]                               # (n_shift, n_rows)
    pos = (bias[None, None, :] - sh[:, :, None] - w0) / dw
    i0 = xp.clip(xp.floor(pos), 0, rows.shape[1] - 2).astype(xp.int32)
    f = xp.clip(pos - i0, 0.0, 1.0).astype(rows.dtype)
    r = xp.arange(rows.shape[0], dtype=xp.int32)[None, :, None]
    T = rows[r, i0] * (1 - f) + rows[r, i0 + 1] * f
    T = T - xp.matmul(xp.matmul(T, Q), Q.T)
    n = xp.sqrt((T * T).sum(axis=2, keepdims=True))
    T = T / xp.where(n > 1e-20, n, 1.0)
    return T.reshape(-1, T.shape[2])


def _fit_cascade(xp, dtype, lib, k, S, Xh, topk, want_tables=False, col_weight=None, gather_bytes=2 ** 29):
    """All variants x shifts x gate maps of cascade k against the prepared maps Xh (n_map, n_col, n_bias) on device.

    Returns host arrays: best (n_map, n_var) totals, cfg (n_map, n_var, 2) [gate-map index, shift index], and the
    per-column misfit of the top-k configurations: tk_tot (n_map, K), tk_cfg (n_map, K, 3), tk_col (n_map, K, n_col).
    col_weight (n_col,) restricts the selection of configurations to weighted (e.g. training) columns; the returned
    per-column misfits always cover every column, so held-out columns can be scored with train-selected nuisances.
    """
    it = lib.items[k]
    nu = it["nu"]
    n_map, n_col, n_bias = Xh.shape
    n_shift, n_rows = len(S.shifts), len(nu)
    wcol = None if col_weight is None else xp.asarray(col_weight, dtype)
    wsum = None if col_weight is None else float(np.sum(col_weight))
    IDX = xp.asarray(nearest_index(nu, S.nu_cols))                                    # (n_maps, n_col)
    cols = xp.arange(n_col, dtype=xp.int32)[None, :]
    nu_d, bias_d = xp.asarray(nu, dtype), xp.asarray(S.bias, dtype)
    sh_d, Q_d = xp.asarray(S.shifts, dtype), xp.asarray(S.Q, dtype)
    X2 = Xh.reshape(n_map * n_col, n_bias)
    best = np.empty((n_map, len(S.variants))); cfg = np.empty((n_map, len(S.variants), 2), np.int32)
    cand_tot, cand_cfg, cand_col, tables = [], [], [], []
    for v, (sE, r) in enumerate(S.variants):
        rows = xp.asarray(lib.rows(k, S.T_K, S.V_mod, sE, r), dtype)
        That = _theory_tensor(xp, rows, dtype(lib.w0), dtype(lib.dw), nu_d, bias_d, sh_d, Q_d)
        G = xp.matmul(X2, That.T)                                                     # (n_map*n_col, n_shift*n_rows)
        M = (1.0 - xp.clip(G, 0.0, None) ** 2).reshape(n_map, n_col, n_shift, n_rows).transpose(0, 1, 3, 2)
        tot_v, cfg_v, col_v = [], [], []
        if n_map == 1 or want_tables:            # reference path (one map at a time; used for the sealed real fits)
            for b in range(n_map):
                if wcol is None:
                    tot = M[b][cols, IDX].sum(axis=1) / n_col                         # (n_maps, n_shift)
                else:
                    tot = (M[b][cols, IDX] * wcol[None, :, None]).sum(axis=1) / wsum
                flat = tot.ravel()
                kk = min(topk, flat.size)
                order = xp.argsort(flat)[:kk]
                g, s = order // n_shift, order % n_shift
                tot_v.append(flat[order]); cfg_v.append(xp.stack([g, s], 1))
                col_v.append(M[b][cols, IDX[g], s[:, None]])                          # (K, n_col)
                if want_tables:
                    tables.append(tot)
            tot_v = xp.stack(tot_v); cfg_v = xp.stack(cfg_v); col_v = xp.stack(col_v)
        else:                                    # batched path: all maps of a chunk in one gather (same arithmetic)
            chunk = max(1, int(gather_bytes // (len(S.maps) * n_col * n_shift * np.dtype(dtype).itemsize)))
            for lo in range(0, n_map, chunk):
                Mb = M[lo:lo + chunk]                                                 # (b, n_col, n_rows, n_shift)
                tot = Mb[:, cols, IDX]                                                # (b, n_maps, n_col, n_shift)
                tot = (tot.sum(axis=2) / n_col) if wcol is None else ((tot * wcol[None, None, :, None]).sum(axis=2) / wsum)
                flat = tot.reshape(tot.shape[0], -1)
                kk = min(topk, flat.shape[1])
                order = xp.argsort(flat, axis=1)[:, :kk]
                g, s = order // n_shift, order % n_shift
                bi = xp.arange(Mb.shape[0])[:, None, None]
                tot_v.append(xp.take_along_axis(flat, order, 1)); cfg_v.append(xp.stack([g, s], 2))
                col_v.append(Mb[bi, cols[None], IDX[g], s[:, :, None]])               # (b, K, n_col)
            tot_v = xp.concatenate(tot_v); cfg_v = xp.concatenate(cfg_v); col_v = xp.concatenate(col_v)
        if xp is not np:
            tot_v, cfg_v, col_v = tot_v.get(), cfg_v.get(), col_v.get()
        best[:, v] = tot_v[:, 0]; cfg[:, v] = cfg_v[:, 0]
        cand_tot.append(tot_v); cand_col.append(col_v)
        cand_cfg.append(np.concatenate([np.full(cfg_v.shape[:2] + (1,), v, np.int64), cfg_v], 2))
    cand_tot = np.concatenate(cand_tot, 1); cand_cfg = np.concatenate(cand_cfg, 1); cand_col = np.concatenate(cand_col, 1)
    order = np.argsort(cand_tot, axis=1, kind="stable")[:, :topk]
    take = lambda a: np.take_along_axis(a, order.reshape(order.shape + (1,) * (a.ndim - 2)), 1)
    out = dict(best=best, cfg=cfg, tk_tot=take(cand_tot), tk_cfg=take(cand_cfg), tk_col=take(cand_col).astype(np.float32))
    if want_tables:
        out["tables"] = np.stack([t.get() if xp is not np else t for t in tables]).reshape(
            len(S.variants), n_map, len(S.maps), n_shift)
    return out


def _worker(device, dtype, lib, S, Xh, topk, jobs, results, timing, want_tables, col_weight=None):
    t0 = time.perf_counter()
    if device is None:
        xp, Xd = np, np.asarray(Xh, dtype)
        ctx = None
    else:
        import cupy as cp
        xp = cp
        ctx = cp.cuda.Device(device); ctx.use()
        Xd = cp.asarray(Xh, dtype)
    n = 0
    while True:
        try:
            k = jobs.get_nowait()
        except queue.Empty:
            break
        results[k] = _fit_cascade(xp, dtype, lib, k, S, Xd, topk, want_tables, col_weight)
        n += 1
    if ctx is not None:
        ctx.synchronize()
    timing[device] = dict(cascades=n, seconds=time.perf_counter() - t0)


def fit_maps(lib, S, X, devices=(0, 1, 2, 3), dtype=None, topk=16, items=None, want_tables=False, col_weight=None):
    """Fit maps X (n_map, n_bias, n_col) [or one (n_bias, n_col)] against library items.

    devices: tuple of GPU ids (one thread per device, dynamic queue) or None for the NumPy float64 reference.
    Returns dict with arrays stacked over cascades: best (n_cas, n_map, n_var), cfg, tk_tot (n_cas, n_map, K),
    tk_cfg (n_cas, n_map, K, 3) [variant, gate map, shift], tk_col (n_cas, n_map, K, n_col), and timing.
    """
    X = np.asarray(X, float)
    X = X[None] if X.ndim == 2 else X
    Xh = prep_maps(X, S.Q)
    items = list(range(len(lib))) if items is None else list(items)
    jobs = queue.Queue()
    for k in items:
        jobs.put(k)
    results, timing = {}, {}
    t0 = time.perf_counter()
    if devices is None:
        _worker(None, dtype or np.float64, lib, S, Xh, topk, jobs, results, timing, want_tables, col_weight)
    else:
        th = [threading.Thread(target=_worker, args=(d, dtype or np.float32, lib, S, Xh, topk, jobs, results, timing,
                                                      want_tables, col_weight)) for d in devices]
        [t.start() for t in th]; [t.join() for t in th]
    if len(results) != len(items):
        raise RuntimeError("a device worker failed; see traceback above")
    out = {key: np.stack([results[k][key] for k in items]) for key in results[items[0]]}
    out["items"] = np.array(items)
    out["timing"] = dict(wall_s=time.perf_counter() - t0, per_device={str(k): v for k, v in timing.items()})
    return out


def _fit_cascade_multi(xp, dtype, lib, k, S, Xh, topk, W, gather_bytes=2 ** 28):
    """Like _fit_cascade (batched path) but selects configurations under several column-weight sets at once.

    W (n_w, n_col): row 0 is normally all ones (full fit); other rows are training folds. The expensive gather over
    gate maps is done once and reduced with every weight row. Per-column misfits are returned for ALL columns, so
    held-out columns are scored with nuisances and cascades chosen on the training columns only.
    Returns tk_tot (n_w, n_map, K), tk_cfg (n_w, n_map, K, 3), tk_col (n_w, n_map, K, n_col).
    """
    it = lib.items[k]
    nu = it["nu"]
    n_map, n_col, n_bias = Xh.shape
    n_shift, n_w = len(S.shifts), len(W)
    IDX = xp.asarray(nearest_index(nu, S.nu_cols))
    cols = xp.arange(n_col, dtype=xp.int32)[None, :]
    nu_d, bias_d = xp.asarray(nu, dtype), xp.asarray(S.bias, dtype)
    sh_d, Q_d = xp.asarray(S.shifts, dtype), xp.asarray(S.Q, dtype)
    Wd = xp.asarray(W / W.sum(1, keepdims=True), dtype)                               # (n_w, n_col)
    X2 = Xh.reshape(n_map * n_col, n_bias)
    chunk = max(1, int(gather_bytes // (len(S.maps) * n_col * n_shift * np.dtype(dtype).itemsize)))
    T, C, P = [], [], []
    for v, (sE, r) in enumerate(S.variants):
        rows = xp.asarray(lib.rows(k, S.T_K, S.V_mod, sE, r), dtype)
        That = _theory_tensor(xp, rows, dtype(lib.w0), dtype(lib.dw), nu_d, bias_d, sh_d, Q_d)
        M = (1.0 - xp.clip(xp.matmul(X2, That.T), 0.0, None) ** 2).reshape(n_map, n_col, n_shift, len(nu)).transpose(0, 1, 3, 2)
        tv, cv, pv = [], [], []
        for lo in range(0, n_map, chunk):
            Mb = M[lo:lo + chunk]
            tot = xp.tensordot(Mb[:, cols, IDX], Wd, axes=([2], [1]))                 # (b, n_maps, n_shift, n_w)
            flat = tot.transpose(3, 0, 1, 2).reshape(n_w, Mb.shape[0], -1)
            kk = min(topk, flat.shape[2])
            order = xp.argsort(flat, axis=2)[:, :, :kk]                               # (n_w, b, K)
            g, s = order // n_shift, order % n_shift
            bi = xp.arange(Mb.shape[0])[None, :, None, None]
            tv.append(xp.take_along_axis(flat, order, 2)); cv.append(xp.stack([g, s], 3))
            pv.append(Mb[bi, cols[None, None], IDX[g], s[..., None]])                 # (n_w, b, K, n_col)
        tv, cv, pv = (xp.concatenate(a, 1) for a in (tv, cv, pv))
        if xp is not np:
            tv, cv, pv = tv.get(), cv.get(), pv.get()
        T.append(tv); P.append(pv)
        C.append(np.concatenate([np.full(cv.shape[:3] + (1,), v, np.int64), cv], 3))
    T, C, P = np.concatenate(T, 2), np.concatenate(C, 2), np.concatenate(P, 2)
    order = np.argsort(T, axis=2, kind="stable")[:, :, :topk]
    return dict(tk_tot=np.take_along_axis(T, order, 2), tk_cfg=np.take_along_axis(C, order[..., None], 2),
                tk_col=np.take_along_axis(P, order[..., None], 2).astype(np.float32))


def fit_maps_multi(lib, S, X, W, devices=(0, 1, 2, 3), dtype=None, topk=8, items=None):
    """Batched fit of maps X (n_map, n_bias, n_col) under several column-weight sets W (n_w, n_col).

    Returns arrays stacked over cascades: tk_tot (n_cas, n_w, n_map, K), tk_cfg (..., 3), tk_col (..., n_col)."""
    Xh = prep_maps(np.asarray(X, float), S.Q)
    items = list(range(len(lib))) if items is None else list(items)
    jobs = queue.Queue()
    for k in items:
        jobs.put(k)
    results, t0 = {}, time.perf_counter()
    W = np.asarray(W, float)

    def work(device):
        if device is None:
            xp, Xd, ctx, dt = np, Xh, None, dtype or np.float64
        else:
            import cupy as cp
            xp, dt = cp, dtype or np.float32
            ctx = cp.cuda.Device(device); ctx.use()
            Xd = cp.asarray(Xh, dt)
        while True:
            try:
                k = jobs.get_nowait()
            except queue.Empty:
                break
            results[k] = _fit_cascade_multi(xp, dt, lib, k, S, Xd, topk, W)
        if ctx is not None:
            ctx.synchronize()

    if devices is None:
        work(None)
    else:
        th = [threading.Thread(target=work, args=(d,)) for d in devices]
        [t.start() for t in th]; [t.join() for t in th]
    if len(results) != len(items):
        raise RuntimeError("a device worker failed; see traceback above")
    out = {key: np.stack([results[k][key] for k in items]) for key in results[items[0]]}
    out["wall_s"] = time.perf_counter() - t0
    return out


def decode(S, cfg3):
    """Human-readable nuisance values of a [variant, gate map, shift] index triple."""
    v, g, s = (int(x) for x in cfg3)
    return dict(sigma_E=float(S.variants[v][0]), r_cf=float(S.variants[v][1]), V_cnp=float(S.maps[g, 0]),
                dV_per_nu=float(S.maps[g, 1]), dE0=float(S.shifts[s, 0]), gamma_tip=float(S.shifts[s, 1]))
