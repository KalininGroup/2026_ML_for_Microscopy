"""Misfit between an observed map and a model map, with the per-column scale profiled out in closed form.

For column j (observed y_j, model m_j), the scale a_j is a nuisance (set-point normalisation, column jitter, tip
glitches all multiply a whole column). With the column weight w_j = 1 / ||y_j||^2 (each column counts once, whatever
its current level), the loss

    R = sum_j w_j || y_j - a_j m_j ||^2

is minimised over a_j by a_j* = (y_j . m_j) / (m_j . m_j)  (the weight is constant inside a column, so it does not
change the optimum), which gives

    R = sum_j (1 - cos^2(y_j, m_j)),   0 <= R <= n_columns.

Columns where the model is zero (|m_j| ~ 0) count as fully missed (1). This is the task-2 objective (noise-free
current). For real data (task 3), `chi2` uses a noise level per channel instead.
"""
import numpy as np


def misfit_columns(y, m):
    """1 - cos^2 per column; y, m: (n_bias, n_col)."""
    yy = np.einsum("ij,ij->j", y, y)
    mm = np.einsum("ij,ij->j", m, m)
    ym = np.einsum("ij,ij->j", y, m)
    ok = (mm > 1e-30) & (yy > 1e-30) & np.isfinite(mm)
    out = np.ones(y.shape[1])
    out[ok] = 1.0 - ym[ok] ** 2 / (yy[ok] * mm[ok])
    return np.clip(out, 0.0, 1.0)


def residual_vector(y, m):
    """Weighted residual (y_j - a_j* m_j) / ||y_j||, flattened (for least squares); sum of squares = misfit."""
    yy = np.sqrt(np.einsum("ij,ij->j", y, y))
    mm = np.einsum("ij,ij->j", m, m)
    a = np.where(mm > 1e-30, np.einsum("ij,ij->j", y, m) / np.where(mm > 1e-30, mm, 1.0), 0.0)
    r = (y - a[None, :] * m) / np.where(yy > 1e-30, yy, 1.0)[None, :]
    return np.nan_to_num(r, nan=1.0, posinf=1.0, neginf=1.0).ravel()


def varpro(y, M, b0=None, iters=60, tol=1e-9):
    """Bilinear fit y_j ~ a_j * (M_j @ b): per-column scales a and a shared transmission b (n_basis,), alternating
    closed-form least squares. Warm-start b0 (the previous solution inside an optimiser) makes it converge in a few
    steps. Stops when the misfit is at round-off or improves by less than `tol` (relative) over 3 steps.
    Returns (residual vector as residual_vector, b)."""
    yn = y / np.maximum(np.linalg.norm(y, axis=0, keepdims=True), 1e-30)
    K = M.shape[2]
    if b0 is None or len(b0) != K or not np.all(np.isfinite(b0)):
        b = np.zeros(K); b[0] = 1.0
    else:
        b = np.asarray(b0, float).copy()
    # Normal equations with per-column Gram matrices, computed once: every iteration then costs O(n_col K^2)
    # instead of a least-squares solve on (n_bias n_col, K). An error delta in b changes the misfit only at
    # O(delta^2), so the squared conditioning of the normal equations does not limit the misfit floor; the
    # returned residual is recomputed directly from b.
    G = np.einsum("ijk,ijl->jkl", M, M)                             # (n_col, K, K)
    h = np.einsum("ijk,ij->jk", M, yn)                              # (n_col, K)
    yy = np.einsum("ij,ij->j", yn, yn)                              # (n_col,), 1 where y_j != 0
    hist = []
    for _ in range(iters):
        mm = np.einsum("k,jkl,l->j", b, G, b)
        a = np.where(mm > 1e-30, (h @ b) / np.where(mm > 1e-30, mm, 1.0), 0.0)
        A = np.einsum("j,jkl->kl", a * a, G)
        rhs = a @ h
        try:
            bn = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            bn = np.linalg.lstsq(A, rhs, rcond=None)[0]
        if not np.all(np.isfinite(bn)):
            break
        b = bn
        f = float(yy.sum() - 2 * (a * (h @ b)).sum() + (a * a * np.einsum("k,jkl,l->j", b, G, b)).sum())
        hist.append(f)
        if f < 1e-13 * y.shape[1] or (len(hist) > 3 and hist[-4] - f <= tol * hist[-4]):
            break
    m = M @ b
    return residual_vector(y, m), b


def table(y, bank):
    """E[j, i] = 1 - cos^2(y_j, bank_i): misfit of observed column j against the model column of theory filling i."""
    yn = y / np.maximum(np.linalg.norm(y, axis=0, keepdims=True), 1e-30)
    bn = bank / np.maximum(np.linalg.norm(bank, axis=0, keepdims=True), 1e-30)
    return np.clip(1.0 - (yn.T @ bn) ** 2, 0.0, 1.0)


def chi2_vector(y, m, sigma):
    """Real data: per-column scale profiled, residual divided by a noise level sigma (scalar or (n_bias, 1))."""
    mm = np.einsum("ij,ij->j", m, m)
    a = np.where(mm > 1e-30, np.einsum("ij,ij->j", y, m) / np.where(mm > 1e-30, mm, 1.0), 0.0)
    return np.nan_to_num((y - a[None, :] * m) / sigma, nan=0.0).ravel()
