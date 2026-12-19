"""Local-magnification (Ronchigram distortion) aberration estimate: register Ronchigrams taken at known knob
changes, solve H(theta; p) d = -g(theta) for p by linear least squares. No specimen model needed."""
import numpy as np
from skimage.registration import phase_cross_correlation

W, AP = 256, 0.045
THD = AP * 1.08
_t = ((np.arange(W) + 0.5) / W * 2 - 1) * THD
SC = np.array([10, 10, 10, 10, 10, 10, 10, 1e4, 1e4, 1e4])  # p units -> Å


def hess_basis(x, y):
    """(10, 3) Hessian [xx, xy, yy] of W(theta) per unit (Å) of each parameter."""
    r2 = x * x + y * y
    return np.array([[1, 0, 1], [1, 0, -1], [0, 1, 0],
                     [6 * x, 2 * y, 2 * x], [2 * y, 2 * x, 6 * y],
                     [2 * x, -2 * y, -2 * x], [2 * y, 2 * x, -2 * y],
                     [3 * x * x + y * y, 2 * x * y, x * x + 3 * y * y],
                     [3 * x * x - 3 * y * y, -6 * x * y, -3 * x * x + 3 * y * y],
                     [6 * x * y, 3 * x * x - 3 * y * y, -6 * x * y]], float)


def grad_basis(x, y):
    """(10, 2) gradient of W per unit (Å) of each parameter."""
    r2 = x * x + y * y
    return np.array([[x, y], [x, -y], [y, x],
                     [3 * x * x + y * y, 2 * x * y], [2 * x * y, x * x + 3 * y * y],
                     [x * x - y * y, -2 * x * y], [2 * x * y, x * x - y * y],
                     [x * r2, y * r2], [x ** 3 - 3 * x * y * y, -3 * x * x * y + y ** 3],
                     [3 * x * x * y - y ** 3, x ** 3 - 3 * x * y * y]], float)


def shifts(I0, I1, patch=32, step=12, rmax=0.042):
    """Displacement d (rad) of each patch of I0 found in I1, at patch centres (rad); with a quality value."""
    out = []
    h = patch // 2
    win = np.outer(np.hanning(patch), np.hanning(patch))
    for cy in range(h, W - h + 1, step):
        for cx in range(h, W - h + 1, step):
            x, y = (cx / W * 2 - 1) * THD, (cy / W * 2 - 1) * THD
            if np.hypot(x, y) + h / W * 2 * THD * 0.75 > rmax:
                continue
            a, b = I0[cy - h:cy + h, cx - h:cx + h], I1[cy - h:cy + h, cx - h:cx + h]
            if a.std() < 1e-3 * (a.mean() + 1e-9) or b.std() < 1e-3 * (b.mean() + 1e-9):
                continue
            s, err, _ = phase_cross_correlation((a - a.mean()) * win, (b - b.mean()) * win, upsample_factor=10, normalization=None)
            dy, dx = -s  # content of a found at +d in b
            out.append((x, y, dx * 2 * THD / W, dy * 2 * THD / W, err))
    return np.array(out)


def solve(meas, w_pow=1.0, huber=3.0, iters=5):
    """meas: list of (shift table, dp vector of the knob change in p units). Returns p estimate (p units)."""
    rows, rhs = [], []
    for tab, dp in meas:
        for x, y, dx, dy, err in tab:
            Hb = hess_basis(x + dx / 2, y + dy / 2) * SC[:, None]  # (10,3)
            g = (grad_basis(x + dx / 2, y + dy / 2) * (dp * SC)[:, None]).sum(0)  # Å·rad, change of grad W
            # H d = -g : rows for x and y components; H = sum p_k Hb_k
            rows.append(Hb[:, 0] * dx + Hb[:, 1] * dy); rhs.append(-g[0])
            rows.append(Hb[:, 1] * dx + Hb[:, 2] * dy); rhs.append(-g[1])
    A, b = np.array(rows), np.array(rhs)
    w = np.ones(len(b))
    for _ in range(iters):
        p, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        r = A @ p - b
        s = 1.4826 * np.median(np.abs(r)) + 1e-12
        w = np.where(np.abs(r) <= huber * s, 1.0, huber * s / np.abs(r))
    return p, A, b, w


def shifts_fast(I0, I1, patch=32, step=12, rmax=0.042, min_q=0.15):
    """Vectorised version of shifts(): all patches in one batched FFT cross-correlation, parabolic sub-pixel peak."""
    h = patch // 2
    win = np.outer(np.hanning(patch), np.hanning(patch))
    cs, A, B = [], [], []
    for cy in range(h, W - h + 1, step):
        for cx in range(h, W - h + 1, step):
            x, y = (cx / W * 2 - 1) * THD, (cy / W * 2 - 1) * THD
            if np.hypot(x, y) + h / W * 2 * THD * 0.75 > rmax:
                continue
            a, b = I0[cy - h:cy + h, cx - h:cx + h], I1[cy - h:cy + h, cx - h:cx + h]
            if a.std() < 1e-3 * (a.mean() + 1e-9) or b.std() < 1e-3 * (b.mean() + 1e-9):
                continue
            cs.append((x, y)); A.append((a - a.mean()) * win); B.append((b - b.mean()) * win)
    if not cs:
        return np.zeros((0, 5))
    A, B = np.array(A), np.array(B)
    na = np.sqrt((A ** 2).sum((1, 2))); nb = np.sqrt((B ** 2).sum((1, 2)))
    xc = np.real(np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(B))) / (na * nb)[:, None, None]
    xc = np.fft.fftshift(xc, axes=(1, 2))
    out = []
    for k in range(len(cs)):
        c = xc[k]; j, i = np.unravel_index(np.argmax(c), c.shape)
        q = c[j, i]
        if q < min_q or not (0 < i < patch - 1 and 0 < j < patch - 1):
            continue
        def par(m1, z, p1):
            den = m1 - 2 * z + p1
            return 0.0 if den == 0 else 0.5 * (m1 - p1) / den
        dx = i - h + par(c[j, i - 1], q, c[j, i + 1]); dy = j - h + par(c[j - 1, i], q, c[j + 1, i])
        out.append((cs[k][0], cs[k][1], dx * 2 * THD / W, dy * 2 * THD / W, q))
    return np.array(out)


def solve_exact(meas, huber=3.0, iters=6):
    """Geometric mapping without linearising: the ray that hits specimen point x(θ)=∇W0(θ) in image 0 reaches θ+d in
    image 1, so ∇W0(θ+d) - ∇W0(θ) = -∇ΔW(θ+d). ∇W0 = G(θ)ᵀ p is linear in p, so this is linear least squares."""
    rows, rhs = [], []
    for tab, dp in meas:
        for x, y, dx, dy, q in tab:
            G1 = grad_basis(x + dx, y + dy) * SC[:, None]; G0 = grad_basis(x, y) * SC[:, None]
            g = ((grad_basis(x + dx, y + dy)) * (dp * SC)[:, None]).sum(0)
            D = G1 - G0
            rows.append(D[:, 0]); rhs.append(-g[0]); rows.append(D[:, 1]); rhs.append(-g[1])
    A, b = np.array(rows), np.array(rhs)
    w = np.ones(len(b))
    for _ in range(iters):
        p, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        r = A @ p - b
        s = 1.4826 * np.median(np.abs(r)) + 1e-12
        w = np.where(np.abs(r) <= huber * s, 1.0, huber * s / np.abs(r))
    return p, A, b, w
