"""Deterministic A1 single-map registration. No training imports or state updates."""
from dataclasses import dataclass
from itertools import product

import cascade_hunters as ch
from cascade_hunters.forward import Grid
import numpy as np
from scipy.ndimage import gaussian_filter1d


FIELDS = ("theta", "eps", "w0w1")
AXES = ("b", "a", "c", "delta", "gamma")
CENTER = np.array([0., 9.5, 0., 0., 0.])
SCALE = np.array([.5, .285, .05, .5, .5])
RADIUS = 2.6 * SCALE
LIMIT = 16  # integer half-width after two refinements
FIXED = dict(center=CENTER.tolist(), medium=SCALE.tolist(), radius_sd=2.6,
             gate_V=30, bias_meV=60, sigma_meV=1.5, mean_guard=1e-12,
             norm_guard=1e-12, max_nu_gap=.151, common_nu=3.7,
             shift_step_meV=.325, shift_max_meV=6.5, grid_points=9,
             refine_steps=2, joint_sweeps=2, chunk=81, bias_atol_mV=1e-5)


def triple(row):
    return tuple(float(row[k]) for k in FIELDS)


def readonly(x):
    x.flags.writeable = False
    return x


def normalize(y, bias):
    """Gate by energy, already restricted to the common pixel window."""
    y = np.clip(y, 0., None)
    y /= y.mean(axis=-1, keepdims=True) + FIXED["mean_guard"]
    return gaussian_filter1d(y, FIXED["sigma_meV"] / (bias[1] - bias[0]), axis=-1)


def physical(q):
    return CENTER + np.asarray(q) * (RADIUS / LIMIT)


def supported(eta):
    """Require full target window even if the instrument samples less of it."""
    b, a, c = np.moveaxis(np.asarray(eta)[..., :3], -1, 0)
    u = FIXED["common_nu"]
    return ((a > 2 * abs(c) * u) &
            (a * u - abs(b + c * u**2) >= FIXED["gate_V"]))


def invert(gate, eta):
    b, a, c = (x[..., None] for x in np.moveaxis(np.asarray(eta)[..., :3], -1, 0))
    x = gate - b
    d = a * a + 4 * c * x
    if np.any(d <= 0) or np.any(a <= 0):
        raise ValueError("nonmonotone gate calibration")
    v = 2 * x / (a + np.sqrt(d))
    if np.any(abs(v) > FIXED["common_nu"] + 1e-12):
        raise ValueError("outside common IPT support")
    return v


def winner(scores, lengths, triples):
    """Inputs follow stable name order. Resolve equal scores physically first."""
    return min(range(len(triples)), key=lambda i: (-scores[i], lengths[i], triples[i], i))


class Library:
    """Each spectral column is rendered at fixed energy shifts before processing."""

    def __init__(self, energy):
        bias = Grid.like("wong2020-low").bias
        self.bias = readonly(bias)
        self.window = readonly(abs(bias) <= FIXED["bias_meV"])
        step = FIXED["shift_step_meV"]
        k = int(FIXED["shift_max_meV"] / step) if energy else 0
        self.shifts = readonly(np.arange(-k, k + 1) * step)
        target = bias[self.window][None, :] - self.shifts[:, None]
        rows = sorted(ch.theory_index(), key=lambda r: r["name"])
        self.triples = tuple(map(triple, rows))
        self.names = tuple(r["name"] for r in rows)
        assert len(rows) == 86
        native = []
        # Allocate once. n_points counts the non-negative grid, including zero.
        capacity = sum(2 * r["n_points"] for r in rows)
        columns = np.empty((capacity, *target.shape))
        pos = 0
        for row in rows:
            t = ch.load_theory(row["name"])
            u = FIXED["common_nu"]
            if not (t.nu[0] <= -u and t.nu[-1] >= u and
                    np.diff(t.nu).max() <= 2 * FIXED["max_nu_gap"] and
                    t.w[0] <= target.min() and t.w[-1] >= target.max()):
                raise ValueError("insufficient theory support")
            native.append(t.nu)
            # Nuisance-off LDOS. Positive setpoint scaling cancels in normalization
            # up to the mean safeguard. Interpolate on the padded native spectrum.
            raw = np.array([np.interp(target, t.w, row_f) for row_f in t.Af])
            columns[pos:pos + len(t.nu)] = normalize(raw, bias)
            pos += len(t.nu)
        self.columns = readonly(columns[:pos])
        self.nu = readonly(np.concatenate(native))
        self.union = readonly(np.unique(self.nu))
        # Bracket each query on each native grid, never blend across a jump.
        offsets = np.cumsum([0] + [len(t) for t in native[:-1]])
        self.right = readonly(np.array([off + np.clip(np.searchsorted(t, self.union),
                                                       1, len(t) - 1)
                                        for off, t in zip(offsets, native)]))
        self.sums = readonly(self.columns.sum(axis=-1))
        self.squares = readonly(np.einsum("ijk,ijk->ij", self.columns, self.columns))
        self.cross = readonly(np.einsum("ijk,ijk->ij", self.columns[:, :-1],
                                        self.columns[:, 1:]))

    def nearest(self, nu):
        # Shape (one or all templates, trials, gates). Broadcast shared grids.
        above = self.right[np.arange(len(self.triples))[:, None, None],
                           np.searchsorted(self.union, nu)]
        return above - (nu - self.nu[above - 1] <= self.nu[above] - nu)


@dataclass(frozen=True)
class Result:
    prediction: dict
    index: int
    eta: np.ndarray
    raw: np.ndarray            # at the selected calibration per template
    score: np.ndarray          # penalized
    max_raw: np.ndarray        # best seen along this search path
    lengths: np.ndarray


def lattice(axes, values):
    table = np.zeros((len(values)**len(axes), 5), dtype=int)
    table[:, axes] = list(product(values, repeat=len(axes)))
    return table


class Match:
    """Map-local sufficient statistics for exact global Pearson on the bank."""

    def __init__(self, lib, sample, energy):
        self.lib = lib
        self.energy = energy
        bias = sample["bias"]
        if not np.allclose(lib.bias, bias, rtol=0, atol=FIXED["bias_atol_mV"]):
            raise ValueError("A1 requires the Wong low bias grid")
        use = abs(sample["gate"]) <= FIXED["gate_V"]
        self.gate = sample["gate"][use]
        x = normalize(sample["didv"][lib.window][:, use].T, lib.bias)
        self.x = x - x.mean()
        self.norm = np.linalg.norm(self.x)
        self.n = self.x.size
        self.mid = len(lib.shifts) // 2
        if energy:
            if self.mid == 0:
                raise ValueError("energy bank required")
            self.dot = lib.columns @ self.x.T
        else:
            self.dot = lib.columns[:, self.mid] @ self.x.T
        self.j = np.arange(len(self.gate))

    def mapping(self, eta):
        if not np.all(supported(eta)):
            raise ValueError("unsafe support")
        nu = invert(self.gate, eta)
        i = self.lib.nearest(nu)
        if not self.energy:
            return i, self.mid, None
        shift = eta[..., 3, None] + eta[..., 4, None] * nu
        z = shift / FIXED["shift_step_meV"] + self.mid
        if z.min() < 0 or z.max() > 2 * self.mid:
            raise ValueError("unsafe energy shift")
        k = np.minimum(z.astype(int), 2 * self.mid - 1)
        return i, k, z - k

    def direct(self, eta):
        """Independent flattened Pearson check, one hypothesis per template."""
        i, k, f = self.mapping(eta)
        y = self.lib.columns[i, k]
        if f is not None:
            y = (1 - f[..., None]) * y + f[..., None] * self.lib.columns[i, k + 1]
        y -= y.mean(axis=(-1, -2), keepdims=True)
        return ((y * self.x).sum(axis=(-1, -2)) /
                (np.linalg.norm(y, axis=(-1, -2)) * self.norm + FIXED["norm_guard"]))

    def scores(self, eta):
        """eta has shape (1 or n_templates, n_trials, 5)."""
        lib = self.lib
        i, k, f = self.mapping(eta)
        if f is None:
            xy = self.dot[i, self.j]
            sy = lib.sums[i, k]
            yy = lib.squares[i, k]
        else:
            g = 1. - f
            xy = g * self.dot[i, k, self.j] + f * self.dot[i, k + 1, self.j]
            sy = g * lib.sums[i, k] + f * lib.sums[i, k + 1]
            yy = (g*g * lib.squares[i, k] + f*f * lib.squares[i, k + 1]
                  + 2*g*f * lib.cross[i, k])
        total = sy.sum(axis=-1)
        var = np.maximum(yy.sum(axis=-1) - total**2 / self.n, 0.)
        return ((xy.sum(axis=-1) - self.x.mean() * total) /
                (self.norm * np.sqrt(var) + FIXED["norm_guard"]))

    def fit(self, free, penalty):
        axes = tuple(AXES.index(x) for x in free)
        count = len(self.lib.triples)
        q = np.zeros((count, 5), dtype=int)
        best = np.full(count, -np.inf)
        peak = best.copy()
        raw = best.copy()
        size = np.full(count, np.inf)
        t = np.arange(count)

        def consider(batch):
            good = supported(physical(batch))
            # Invalid hypotheses can never win. Substitute a safe placeholder
            # for vectorized evaluation only, then mask before comparison.
            rho = self.scores(physical(np.where(good[..., None], batch, 0)))
            rho = np.where(good, rho, -np.inf)
            cost = np.broadcast_to((batch**2).sum(axis=-1), rho.shape)
            s = rho - penalty * (2.6 / LIMIT)**2 * cost
            peak[:] = np.maximum(peak, rho.max(axis=1))
            val = s.max(axis=1)
            ix = np.where(s == val[:, None], cost, np.inf).argmin(axis=1)
            length = cost[t, ix]
            change = (val > best) | ((val == best) & (length < size))
            q[change] = np.broadcast_to(batch, (*rho.shape, 5))[t, ix][change]
            best[change], raw[change] = val[change], rho[t, ix][change]
            size[change] = length[change]

        def sweep(active, values, relative, shared=False):
            origin = q[:1].copy() if shared else q.copy()
            if not relative:
                origin[:, active] = 0
            grid = lattice(active, values)
            chunk = FIXED["chunk"]
            for k in range(0, len(grid), chunk):
                consider(np.clip(origin[:, None, :] + grid[k:k + chunk], -LIMIT, LIMIT))

        coarse = range(-LIMIT, LIMIT + 1, 4)
        if not axes:
            consider(q[:1, None].copy())
        elif len(axes) <= 3:
            sweep(axes, coarse, False, True)
        else:
            # Five-term design uses conditional block sweeps, not a 9^5 product.
            for step in range(FIXED["joint_sweeps"]):
                sweep((0, 1, 2), coarse, False, step == 0)
                sweep((3, 4), coarse, False)
        if axes:
            for width in (2, 1):
                sweep(axes, (-width, 0, width), True)
        i = winner(best, size, self.lib.triples)
        return Result(dict(zip(FIELDS, self.lib.triples[i])), i, physical(q), raw,
                      best, peak, size * (2.6 / LIMIT)**2)


def register(lib, sample, params):
    free = params["free"]
    energy = any(x in free for x in AXES[3:])
    return Match(lib, sample, energy).fit(free, params["penalty"])


def build(config, seed, files):
    if files or seed != 31 or config["fixed"] != FIXED:
        raise ValueError("unexpected A1 specification")
    lib = Library(any(x in config["free"] for x in AXES[3:]))

    def predict(sample):
        return register(lib, sample, config).prediction

    return predict
