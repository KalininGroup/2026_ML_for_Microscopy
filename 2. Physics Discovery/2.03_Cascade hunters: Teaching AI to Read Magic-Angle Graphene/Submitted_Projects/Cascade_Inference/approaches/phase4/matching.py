"""Registered A1-style comparison on the shared real-data energy window."""
import numpy as np
import cascade_hunters as ch

from .observables import (compare, correlation, energy_grid, nearest, sample_energy, triple)


def gate_factor(gate):
    return 10. if max(abs(gate)) <= 10 else 1.


def laws(cfg):
    limits = [cfg[key] for key in ("offsets", "scales", "curvatures")]
    values = [np.linspace(lo, hi, round((hi - lo) / step) + 1) for lo, hi, step in limits]
    grid = np.stack(np.meshgrid(*values, indexing="ij"), -1).reshape(-1, 3)
    b, a, c = grid.T
    u = cfg["support"]
    good = (a > 2 * u * abs(c)) & (a * u - abs(b + c * u**2) >= cfg["gate_limit"])
    grid = grid[good]
    steps = np.array([s for _, _, s in limits])
    distance = np.sum(np.rint((grid - cfg["center"]) / steps) ** 2, axis=1)
    return grid[np.argsort(distance, kind="stable")]


def inverse(x, grid):
    b, a, c = grid.T[:, :, None]
    u = x - b
    disc = a * a + 4 * c * u
    if np.any(disc <= 0):
        raise ValueError("Nonmonotone filling calibration")
    return 2 * u / (a + np.sqrt(disc))


def library(energies, settings):
    """Build every fixed projection/broadening bank in one pass over public theory."""
    rows = sorted(ch.theory_index(), key=triple)
    tables = {k: [] for k in settings}
    for row in rows:
        t = ch.load_theory(row["name"])
        for key, (projection, sigma) in settings.items():
            if projection not in ("f", "total"):
                raise ValueError("Unrecognized projection")
            spectra = t.Af if projection == "f" else t.Af + t.Ac
            tables[key].append((t.nu, sample_energy(t.w, spectra, energies, sigma)))
    return [triple(row) for row in rows], tables


class Bank:
    """Use A1's column sufficient statistics on each template's own filling grid."""
    def __init__(self, points, tables, grid):
        self.points = points
        self.tables = tables
        self.grid = grid
        self.n = len(points)
        self.nu = np.concatenate([t[0] for t in tables])
        self.columns = np.concatenate([t[1] for t in tables])
        self.sy = self.columns.sum(1)
        self.yy = np.einsum("ij,ij->i", self.columns, self.columns)
        self.union = np.unique(self.nu)
        offsets = np.cumsum([0] + [len(t[0]) for t in tables[:-1]])
        self.right = np.stack([offset + np.clip(np.searchsorted(t, self.union), 1, len(t) - 1)
                               for offset, (t, _) in zip(offsets, tables)])
        for t, _ in tables:
            if t[0] > -3.7 or t[-1] < 3.7 or np.diff(t).max() > .302:
                raise ValueError("Insufficient IPT coverage")

    def scores(self, x, y):
        """Return every template × calibration correlation without making a cube of images."""
        z = y - y.mean()
        norm = np.linalg.norm(z)
        if norm <= 0:
            raise ValueError("Featureless map")
        dot = self.columns @ z.T
        j = np.arange(len(x))
        result = np.empty((self.n, len(self.grid)))
        for start in range(0, len(self.grid), 48):
            sl = slice(start, start + 48)
            nu = inverse(x, self.grid[sl])
            if np.max(abs(nu)) > 3.7 + 1e-10:
                raise ValueError("Extrapolation in search")
            hi = self.right[:, np.searchsorted(self.union, np.clip(nu, -3.7, 3.7))]
            i = hi - (nu - self.nu[hi - 1] <= self.nu[hi] - nu)
            sy = self.sy[i].sum(-1)
            yy = self.yy[i].sum(-1)
            numerator = dot[i, j].sum(-1) - z.mean() * sy
            result[:, sl] = numerator / (norm * np.sqrt(yy - sy * sy / z.size))
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite profile")
        return result

    def render(self, x, i, k):
        nu = inverse(x, self.grid[[k]])[0]
        fills, table = self.tables[i]
        return table[nearest(fills, nu)]


def ranked(scores, grid, cfg):
    # Lattice is ordered by length, material index is lexicographic.
    calibration = scores.argmax(1)
    peaks = scores[np.arange(len(scores)), calibration]
    steps = [cfg[key][-1] for key in ("offsets", "scales", "curvatures")]
    length = np.sum(np.rint((grid[calibration] - cfg["center"]) / steps) ** 2, axis=1)
    order = np.lexsort((np.arange(len(peaks)), length, -peaks))
    return order, calibration, peaks


def diagnostics(y, theory, energy):
    z1, z2 = y - y.mean(), theory - theory.mean()
    product = z1 * z2 / (np.linalg.norm(z1) * np.linalg.norm(z2))
    m = abs(energy)
    bands = [float(product[:, use].sum()) for use in (m <= 5, (m > 5) & (m <= 20), m > 20)]
    return dict(bands=bands, dynamic=correlation(y - y.mean(0), theory - theory.mean(0)),
                static=correlation(y, np.broadcast_to(y.mean(0), y.shape)),
                rms=float(np.sqrt(np.mean((y - theory) ** 2))))


def fit(bank, x, y, e, cfg, mode="quadratic", profile=False, transfer=None, scores=None):
    if scores is None:
        scores = bank.scores(x, y)
    if mode == "affine":
        scores = np.where(bank.grid[:, 2] == 0, scores, -np.inf)
    elif mode == "nominal":
        scores = np.where(np.all(bank.grid == cfg["center"], axis=1), scores, -np.inf)
    order, calibration, peaks = ranked(scores, bank.grid, cfg)

    def describe(i):
        k = calibration[i]
        model = bank.render(x, i, k)
        if not np.isclose(peaks[i], correlation(y, model), rtol=0, atol=2.e-10):
            raise ValueError("Direct Pearson mismatch")
        return dict(point=bank.points[i], eta=bank.grid[k].tolist(), rho=float(peaks[i]),
                    **diagnostics(y, model, e))

    i = order[0]
    result = describe(i)
    result["second"] = describe(order[1])
    if transfer is not None:
        xt, yt = transfer
        result["transfer"] = correlation(yt, bank.render(xt, i, calibration[i]))
    if profile:
        result["material"] = [dict(point=bank.points[j], rho=float(peaks[j]),
                                   eta=bank.grid[calibration[j]].tolist()) for j in order]
        result["scale"] = [[float(a), float(scores[:, bank.grid[:, 1] == a].max())]
                           for a in np.unique(bank.grid[:, 1])]
        result["competitive"] = [int((peaks >= peaks[i] - gap).sum()) for gap in cfg["gaps"]]
    return result, i


class Study:
    def __init__(self, cfg, full=True):
        self.cfg = cfg
        self.e = energy_grid(cfg["energy_limit"])
        grid = laws(cfg)
        settings = {"primary": ("f", cfg["sigma"])}
        if full:
            settings.update(broad=("f", 3.), total=("total", cfg["sigma"]))
        points, tables = library(self.e, settings)
        self.banks = {k: Bank(points, v, grid) for k, v in tables.items()}

    def evaluate(self, sample, full=True):
        b, g, d = (sample[k] for k in ("bias", "gate", "didv"))
        factor = gate_factor(g)
        x = g * factor
        e, cfg = self.e, self.cfg
        bank = self.banks["primary"]
        limit = cfg["gate_limit"]
        use = abs(x) <= limit
        y = sample_energy(b, d.T, e, cfg["sigma"])
        xx, yy = x[use], y[use]
        scores = bank.scores(xx, yy)
        primary, i = fit(bank, xx, yy, e, cfg, profile=full, scores=scores)
        if not full:
            return primary
        variants = {}
        for key in ("nominal", "affine"):
            variants[key] = fit(bank, xx, yy, e, cfg, mode=key, scores=scores)[0]
        for key, scale in (("small", .8), ("large", 1.2)):
            alt = x * scale
            mask = abs(alt) <= limit
            variants[key] = fit(bank, alt[mask], y[mask], e, cfg)[0]
        for key, energy, width in (("shift_minus", e - 2, cfg["sigma"]),
                                   ("shift_plus", e + 2, cfg["sigma"]),
                                   ("reversed", -e, cfg["sigma"]),
                                   ("broad", e, 3.), ("total", e, cfg["sigma"])):
            alt = sample_energy(b, d[:, use].T, energy, width)
            variants[key] = fit(self.banks.get(key, bank), xx, alt, e, cfg)[0]
        for key, sign in (("negative", -1), ("positive", 1)):
            if max(sign * x) < limit:
                continue
            mask = sign * xx > 0
            test = (xx[~mask & (xx != 0)], yy[~mask & (xx != 0)]) if max(-sign * x) >= limit else None
            variants[key] = fit(bank, xx[mask], yy[mask], e, cfg, transfer=test)[0]
        physical = {key: compare(e, x, y, eta, bank.tables[i], cfg["pin_tolerances"])
                    for key, eta in (("primary", primary["eta"]), ("nominal", cfg["center"]))}
        return dict(factor=factor, n_gate=len(xx), primary=primary, variants=variants, physical=physical)
