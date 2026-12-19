"""Observation-only acquisition policy. Distances in A, time in seconds."""
from functools import lru_cache
import numpy as np
from scipy.linalg import expm, solve_triangular
from scipy.ndimage import gaussian_filter, laplace
from scipy.spatial.distance import cdist

Z = np.array([0., .2, .45, .75, 1.1, 1.55, 2.1, 2.8, 3.6, 4.6, 5.6, 6.5])
METHODS = ['uniform', 'raster', 'df', 'gp', 'slow_active', 'fast_raw', 'fast_grid', 'fixed', 'pilot']
ANCHORS = [(x, y) for x in (.7, 19.2) for y in (.7, 19.2)]
A_MAT = np.array([
    [-np.pi * 28520 / 3000 - 16 * np.pi, -2 * np.pi, 2 * np.pi],
    [300., 0., 0.],
    [0., 0., 0.],
])


@lru_cache(None)
def step_matrix(dt):
    return expm(dt * A_MAT)


@lru_cache(None)
def transition(dt):
    # State = [phase, integral correction, unknown equilibrium shift].
    return step_matrix(dt)[0]


def estimate(previous, reading, dt):
    a, b, c = transition(dt)
    drive, phase = previous
    return (reading[1] - a * phase - b * (drive - 8 * phase)) / c


class DualObserver:
    """2-state Kalman observer for [phase, b] with dual-channel GLS df estimation."""
    def __init__(self, r_phase=1e-6, r_drive=1.6e-3):
        self.x = None
        self.P = np.diag([1e-6, 1e-4])
        self.r_phase = r_phase
        self.r_drive = r_drive
        self.H = np.array([[1., 0.], [8., 1.]])

    def set_noise(self, sigma_df):
        m = max(sigma_df / 0.04, 0.05)
        self.r_phase = (0.001 * m) ** 2
        self.r_drive = (0.04 * m) ** 2

    def settle(self, obs):
        drive, phase = obs
        self.x = np.array([phase, drive - 8.0 * phase])
        self.P = np.diag([self.r_phase, self.r_drive + 64.0 * self.r_phase])
        return drive

    def step(self, obs, dt):
        drive, phase = obs
        M = step_matrix(dt)
        F, g = M[:2, :2], M[:2, 2]
        pred = F @ self.x
        y = np.array([phase, drive])
        hg = self.H @ g
        R = np.diag([self.r_phase, self.r_drive])
        S = self.H @ (F @ self.P @ F.T) @ self.H.T + R
        Sinv_hg = np.linalg.solve(S, hg)
        df_hat = float((Sinv_hg @ (y - self.H @ pred)) / (hg @ Sinv_hg))
        x_pred = pred + g * df_hat
        P_pred = F @ self.P @ F.T + (1.0 / float(hg @ Sinv_hg)) * np.outer(g, g)
        K = P_pred @ self.H.T @ np.linalg.inv(self.H @ P_pred @ self.H.T + R)
        self.x = x_pred + K @ (y - self.H @ x_pred)
        self.P = (np.eye(2) - K @ self.H) @ P_pred
        return df_hat


def estimate_noise_2d(values):
    """Immerkaer 2D Laplacian MAD noise estimator (observation-only)."""
    if values.shape[0] < 4:
        return 0.0
    lap = laplace(values)[1:-1, 1:-1]
    return float(np.median(np.abs(lap)) / (0.6745 * np.sqrt(20.0)))


def refine(grid, values, count, method, sigma_est=0.0):
    centers = (grid[:-1, :-1] + grid[1:, 1:]) / 2
    if len(grid) <= 5:
        mid = (grid[:-1, :, :] + grid[1:, :, :]) / 2
        centers = np.concatenate([centers, mid], axis=1)
    if method == 'gp':
        p = grid.reshape(-1, 2)
        stride = max(1, int(np.ceil(len(p) / 180)))
        p = p[::stride]
        v = values.ravel()[::stride]
        k = np.exp(-cdist(p, p, 'sqeuclidean') / 4.5)
        l = np.linalg.cholesky(k + .01 * np.eye(len(p)))
        cross = np.exp(-cdist(p, centers.reshape(-1, 2), 'sqeuclidean') / 4.5)
        w = solve_triangular(l, cross, lower=True)
        mean = solve_triangular(l, v - v.mean(), lower=True) @ w
        score = (abs(mean) + 2 * v.std() * np.sqrt(np.maximum(0, 1 - (w * w).sum(0)))).reshape(centers.shape[:2])
    elif method == 'df':
        score = np.hypot(*np.gradient(values))[:-1, :-1]
    else:
        blur = 0.0 if (method != 'pilot' or sigma_est < 0.015) else (0.7 if sigma_est < 0.08 else 1.2)
        field = gaussian_filter(values, sigma=blur) if blur > 0 else values
        curvature = abs(laplace(field))
        score = sum(curvature[i:i + len(centers), j:j + len(centers)] for i in range(2) for j in range(2))
    if score.shape != centers.shape[:2]:
        score = np.concatenate([score, (score + np.roll(score, 1, axis=1)) / 2, score[:, -1:]], axis=1)
    selected = np.argsort(-score.ravel(), kind='stable')[:count]
    selected.sort()
    return centers.reshape(-1, 2)[selected], score.ravel()[selected]


def _acquire_pilot(measure, budget, target_time, *, phase_only=False, fixed_dwell=False):
    """PotentialPilot v2: online noise probe, adaptive dwell, dual-channel Kalman observer, 3D drift revisit."""
    observer = DualObserver()
    obs0 = measure(0.7, 0.7, 0.0, 0.18)
    observer.settle(obs0)
    elapsed = 0.18
    history = [(elapsed, 0.7, 0.7, 0.0, 0.18, 'settle_probe', obs0[0], obs0[1], obs0[0])]
    probe_reads = []
    for _ in range(6):
        r = measure(0.7, 0.7, 0.0, 0.012)
        elapsed += 0.012
        probe_reads.append(r)
        history.append((elapsed, 0.7, 0.7, 0.0, 0.012, 'probe', r[0], r[1], r[0]))

    sig_d = float(np.std([r[0] for r in probe_reads], ddof=1))
    sig_p = float(np.std([r[1] for r in probe_reads], ddof=1))
    noise_mult = max(sig_d / 0.04, sig_p / 0.001)
    dt = 0.025 if noise_mult > 1.8 else (0.016 if noise_mult > 0.4 else 0.012)
    if fixed_dwell:
        dt = .012
    observer.set_noise(max(sig_d, 0.002))

    do_drift = budget >= 45
    drift_n = 7
    drift_reserve = (0.18 + (4 + drift_n * drift_n) * dt) if do_drift else 0.0
    cap_time = min(budget, target_time)
    remaining = cap_time - elapsed - drift_reserve - len(Z) * (0.18 + 4 * dt)
    if remaining <= 0:
        raise ValueError('insufficient time for pilot')

    total = int(remaining / dt)
    weights = np.array([1.70, 1.55, 1.45, 1.35, 1.20, 1.05, 0.95, 0.80, 0.65, 0.50, 0.40, 0.40])
    allocation = (total - 9 * len(Z)) * weights / weights.sum()
    quotas = 9 + np.floor(allocation).astype(int)
    quotas[np.argsort(-(allocation % 1))[:total - quotas.sum()]] += 1

    def visit(x, y, z, duration, kind):
        nonlocal elapsed
        if elapsed + duration > budget + 1e-7:
            raise RuntimeError('budget exceeded')
        obs = measure(x, y, z, duration)
        elapsed += duration
        val = observer.settle(obs) if kind == 'settle' else observer.step(obs, duration)
        if phase_only and kind != 'settle':
            val = estimate(history[-1][6:8], obs, duration)
        history.append((elapsed, x, y, z, duration, kind, obs[0], obs[1], val))
        return val

    for z, quota in zip(Z, quotas):
        visit(0.7, 0.7, z, 0.18, 'settle')
        for x, y in ANCHORS:
            visit(x, y, z, dt, 'gold')
        coarse_frac = 0.80 if noise_mult > 1.8 else 0.64
        n = min(int(np.sqrt(quota)), max(3, int(np.ceil(np.sqrt(coarse_frac * quota)))))
        while n * n + (n - 1) ** 2 + (n * (n - 1) if n <= 5 else 0) < quota:
            n += 1
        axis = np.linspace(0.5, 19.4, n)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1)
        values = np.zeros((n, n))
        for j, row in enumerate(grid):
            order = range(n - 1, -1, -1) if j % 2 else range(n)
            for i in order:
                values[j, i] = visit(row[i][0], row[i][1], z, dt, 'coarse')
        extra_count = quota - n * n
        if extra_count > 0:
            sig_layer = max(sig_d, estimate_noise_2d(values))
            extra, _ = refine(grid, values, extra_count, 'pilot', sigma_est=sig_layer)
            for pt in extra:
                visit(pt[0], pt[1], z, dt, 'refine')

    if do_drift:
        visit(0.7, 0.7, 0.0, 0.18, 'settle')
        for x, y in ANCHORS:
            visit(x, y, 0.0, dt, 'drift_gold')
        ax_d = np.linspace(2.5, 17.4, drift_n)
        gd = np.stack(np.meshgrid(ax_d, ax_d), axis=-1)
        for j, row in enumerate(gd):
            order = range(drift_n - 1, -1, -1) if j % 2 else range(drift_n)
            for i in order:
                visit(row[i][0], row[i][1], 0.0, dt, 'drift_check')
    return history


def acquire(measure, method, budget, *, phase_only=False, fixed_dwell=False):
    if method not in METHODS or budget < 20:
        raise ValueError('unknown method or insufficient budget')
    fast = method in ('fast_raw', 'fast_grid', 'fixed', 'pilot')
    dt_ref = .012 if fast else .15
    remaining = budget - len(Z) * (.18 + 4 * dt_ref)
    if remaining <= 0:
        raise ValueError('insufficient time for references')
    side = int(np.sqrt(remaining / len(Z) / dt_ref))
    if side < 3:
        raise ValueError('insufficient time for 3x3 grid')
    if method == 'pilot':
        # Strictly cap pilot simulated time at <= matched fast_grid simulated time
        fast_grid_time = len(Z) * (.18 + (4 + side * side) * .012)
        return _acquire_pilot(measure, budget, fast_grid_time, phase_only=phase_only, fixed_dwell=fixed_dwell)

    active = method in ('df', 'gp', 'slow_active', 'fixed')
    correct = method in ('fast_grid', 'fixed')
    dt = dt_ref
    weights = np.ones(len(Z))
    if method in ('slow_active', 'fixed'):
        weights = np.array([1.55, 1.45, 1.35, 1.25, 1.2, 1.1, 1, .9, .8, .65, .45, .30])
    total = side ** 2 * len(Z)
    allocation = (total - 9 * len(Z)) * weights / weights.sum()
    quotas = 9 + np.floor(allocation).astype(int)
    quotas[np.argsort(-(allocation % 1))[:total - quotas.sum()]] += 1
    elapsed = 0.
    history = []
    prev = None

    def visit(x, y, duration, kind):
        nonlocal prev, elapsed
        if elapsed + duration > budget + 1e-7:
            raise RuntimeError('budget exceeded')
        obs = measure(x, y, z, duration)
        elapsed += duration
        value = estimate(prev, obs, duration) if correct and kind != 'settle' else obs[0]
        history.append((elapsed, x, y, z, duration, kind, *obs, value))
        prev = obs
        return value

    for z, quota in zip(Z, quotas):
        visit(.7, .7, .18, 'settle')
        for x, y in ANCHORS:
            visit(x, y, dt, 'gold')
        n = min(int(np.sqrt(quota)), int(np.ceil(np.sqrt(.72 * quota)))) if active else side
        if active and n <= 5:
            n = max(3, int(np.sqrt(.72 * quota)))
            if n * n + (n - 1) * (2 * n - 1) < quota:
                n += 1
        if n * n + (n - 1) ** 2 + (n * (n - 1) if n <= 5 else 0) < quota:
            raise ValueError('increase budget')
        axis = np.linspace(.5, 19.4, n)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1)
        values = np.zeros((n, n))
        for j, row in enumerate(grid):
            order = range(n - 1, -1, -1) if j % 2 and method != 'uniform' else range(n)
            for i in order:
                values[j, i] = visit(*row[i], dt, 'coarse')
        if active:
            extra, _ = refine(grid, values, quota - n * n, method)
            for point in extra:
                visit(*point, dt, 'refine')
    assert len(history) == total + len(Z) * 5
    return history
