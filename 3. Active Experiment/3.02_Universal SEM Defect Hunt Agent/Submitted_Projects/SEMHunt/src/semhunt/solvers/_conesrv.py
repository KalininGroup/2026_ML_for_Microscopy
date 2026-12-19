"""Server templates for the cone-angle fit, learned from practice specimens of known truth.

The competition server renders conical pillars differently from the public page (the cause is not known; see HANDOFF
section 8): fitted with the local bank, a server profile leaves a residual three to eight times the local one and a
fit / truth that wanders between 0.975 and 1.07 with the angle. The practice task gives many specimens whose true
angle is known exactly (bracketing, ``scripts/probe.py``; the generator draws the angle on a 0.1 degree grid), so the
server's own profile can be learned:

    server profile(r) = gain * [ bank(rad, cone, blur)(r) + D(r - rad, cone) ] + offset

``D`` is a table over (distance from the pillar edge, cone angle): at each angle, a kernel-weighted local-linear mean
(Gaussian in the TRUE angle) of the residuals that the pinned specimens leave against the bank at their true angle.
A new profile is then fitted with bank + D, radius, cone and blur free. With D the residual of a server profile is at
the level of a local one, and the fitted cone is unbiased by construction wherever practice specimens are dense.

D is a function of the angle and of the distance from the edge; optionally (``rad_ridge``) it also carries a slope in
the pillar radius, ``D + (rad - R0(cone)) / RAD_UNIT * D1``, because above 9 degrees the error of the plain table
grows with the radius. What the neighbors add at small pitch is not in it. The table is built by
``scripts/cone_calibrate.py`` (which also cross-validates it over specimens) and stored in
``data/cone_server_templates.npz``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

RHO = np.arange(-220.0, 171.0, 1.0)        # nm from the fitted pillar radius
CG = np.arange(2.6, 17.01, 0.1)            # cone angles of the table [deg]
CG_STEP = 0.1
R_LO, R_PAST_EDGE = 2.0, 170.0             # fit window: from 2 nm to 170 nm past the radius (and inside half a pitch)
BLUR_MAX = 30.0
RAD_UNIT = 0.02                            # um: the unit of the radius slope (about one sd of the server's radii)


def window(r: np.ndarray, rad: float, pitch_um: float) -> np.ndarray:
    rho = r - rad * 1000.0
    return (r >= R_LO) & (r <= min(0.5 * pitch_um * 1000.0 - 2.0, rad * 1000.0 + R_PAST_EDGE)) & (rho >= RHO[0]) & (rho <= RHO[-1])


class ServerTemplates:
    def __init__(self, bank, D: np.ndarray | None = None, meta: dict | None = None, D1: np.ndarray | None = None,
                 R0: np.ndarray | None = None):
        self.bank = bank
        self.D = np.zeros((len(CG), len(RHO))) if D is None else np.asarray(D, dtype=np.float64)
        self.D1 = None if D1 is None else np.asarray(D1, dtype=np.float64)       # slope per RAD_UNIT of radius
        self.R0 = None if R0 is None else np.asarray(R0, dtype=np.float64)       # reference radius at each angle [um]
        self.meta = meta or {}

    # ------------------------------------------------------------------ model
    def delta(self, rho: np.ndarray, cone: float, rad: float | None = None) -> np.ndarray:
        x = (min(max(cone, CG[0]), CG[-1]) - CG[0]) / CG_STEP
        i = int(min(np.floor(x), len(CG) - 2))
        f = x - i
        d = (1.0 - f) * self.D[i] + f * self.D[i + 1]
        if self.D1 is not None and rad is not None:
            u = (rad - ((1.0 - f) * self.R0[i] + f * self.R0[i + 1])) / RAD_UNIT
            d = d + min(max(u, -2.5), 2.5) * ((1.0 - f) * self.D1[i] + f * self.D1[i + 1])
        return np.interp(rho, RHO, d)

    def model(self, rad: float, cone: float, r: np.ndarray, blur: float) -> np.ndarray:
        return self.bank.template(rad, cone, r, blur) + self.delta(r - rad * 1000.0, cone, rad)

    def solve(self, pr: dict, rad: float, cone: float, blur: float):
        """Gain and offset by weighted least squares; returns (mean squared residual, (gain, offset), mask)."""
        r, p, n = pr["r"], pr["p"], pr["n"]
        m = window(r, rad, float(pr["pitch_um"]))
        t = self.model(rad, cone, r[m], blur)
        w = n[m]
        sw = np.sqrt(w)
        A = np.c_[t, np.ones_like(t)]
        sol, *_ = np.linalg.lstsq(A * sw[:, None], p[m] * sw, rcond=None)
        e = p[m] - A @ sol
        return float((w * e * e).sum() / w.sum()), sol, m

    def _ok(self, rad: float, blur: float) -> bool:
        return self.bank.rads[0] <= rad <= self.bank.rads[-1] and 0.0 <= blur <= BLUR_MAX

    # ------------------------------------------------------------------ fits
    def nuisance(self, pr: dict, cone: float, rad0: float, blur0: float) -> dict:
        """Radius and blur of a profile whose cone angle is known."""
        def cost(x):
            return self.solve(pr, x[0], cone, x[1])[0] if self._ok(x[0], x[1]) else 1e30
        s = np.array([rad0, min(max(blur0, 0.5), BLUR_MAX - 2.0)])
        res = minimize(cost, s, method="Nelder-Mead",
                       options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 300, "initial_simplex": [s, s + [0.003, 0], s + [0, 1.5]]})
        c, sol, m = self.solve(pr, res.x[0], cone, res.x[1])
        return {"rad": float(res.x[0]), "blur": float(res.x[1]), "gain": float(sol[0]), "offset": float(sol[1]), "cost": c, "mask": m}

    def fit(self, pr: dict, rad0: float, cone0: float, blur0: float, starts=(0.0, -0.35, 0.35)) -> dict:
        """Radius, cone and blur of a profile; started at ``cone0`` and at the offsets in ``starts`` [deg]."""
        def cost(x):
            if not (self._ok(x[0], x[2]) and CG[0] <= x[1] <= CG[-1]):
                return 1e30
            return self.solve(pr, x[0], x[1], x[2])[0]
        best = None
        b = min(max(blur0, 0.5), BLUR_MAX - 2.0)
        for d in starts:
            s = np.array([rad0, min(max(cone0 + d, CG[0] + 0.3), CG[-1] - 0.3), b])
            res = minimize(cost, s, method="Nelder-Mead",
                           options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 500,
                                    "initial_simplex": [s, s + [0.003, 0, 0], s + [0, 0.25, 0], s + [0, 0, 1.5]]})
            if best is None or res.fun < best.fun:
                best = res
        c, sol, _ = self.solve(pr, best.x[0], best.x[1], best.x[2])
        return {"rad": float(best.x[0]), "cone": float(best.x[1]), "blur": float(best.x[2]), "gain": float(sol[0]),
                "offset": float(sol[1]), "cost": c}

    # ------------------------------------------------------------------ storage
    def save(self, path) -> None:
        import json
        extra = {} if self.D1 is None else {"D1": self.D1.astype(np.float32), "R0": self.R0}
        np.savez_compressed(path, D=self.D.astype(np.float32), rho=RHO, cones=CG, meta=json.dumps(self.meta), **extra)

    @classmethod
    def load(cls, path, bank):
        import json
        try:
            z = np.load(path)
            if z["D"].shape != (len(CG), len(RHO)):
                return None
            return cls(bank, z["D"], json.loads(str(z["meta"])), z["D1"] if "D1" in z else None, z["R0"] if "R0" in z else None)
        except (OSError, ValueError, KeyError):
            return None


def train(bank, items: list[dict], bw: float = 0.4, iters: int = 3, rad_ridge: float | None = None) -> ServerTemplates:
    """``items``: dicts with ``pr`` (profile), ``truth`` [deg], ``rad`` and ``blur`` (a bank fit, as the start) and
    optionally ``w`` (weight). Alternates: radius and blur of every specimen at its true angle under the current
    table; the table as the kernel local-linear mean of their residuals against the bank. ``rad_ridge``: also fit a
    slope in the radius, damped by this ridge (relative to the kernel weight; None: no slope)."""
    M = ServerTemplates(bank)
    t = np.array([s["truth"] for s in items], dtype=np.float64)
    start = [(s["rad"], min(s["blur"], 20.0)) for s in items]
    for _ in range(iters):
        E = np.zeros((len(items), len(RHO)))
        V = np.zeros((len(items), len(RHO)))
        rads = np.zeros(len(items))
        for k, s in enumerate(items):
            f = M.nuisance(s["pr"], s["truth"], *start[k])
            start[k] = (f["rad"], f["blur"])
            rads[k] = f["rad"]
            m = f["mask"]
            r, p = s["pr"]["r"][m], s["pr"]["p"][m]
            e = (p - f["offset"]) / f["gain"] - bank.template(f["rad"], s["truth"], r, f["blur"])
            rho = r - f["rad"] * 1000.0
            E[k] = np.interp(RHO, rho, e)
            V[k] = ((RHO >= rho.min()) & (RHO <= rho.max())) * float(s.get("w", 1.0))
        D = np.zeros((len(CG), len(RHO)))
        D1 = np.zeros((len(CG), len(RHO)))
        R0 = np.zeros(len(CG))
        for j, c in enumerate(CG):
            w = np.exp(-0.5 * ((t - c) / bw) ** 2)
            if w.sum() < 1.5:                         # thin: the four nearest specimens, equally
                w = np.zeros(len(t))
                w[np.argsort(np.abs(t - c))[:4]] = 1.0
            W = w[:, None] * V
            x = (t - c)[:, None]
            if rad_ridge is None:
                s0 = W.sum(0) + 1e-9
                s1 = (W * x).sum(0)
                s2 = (W * x * x).sum(0) + 1e-3 * s0
                t0 = (W * E).sum(0)
                t1 = (W * x * E).sum(0)
                D[j] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1 + 1e-12)
                continue
            R0[j] = (w * rads).sum() / w.sum()
            X = np.c_[np.ones(len(t)), t - c, (rads - R0[j]) / RAD_UNIT]
            A = np.einsum("kb,ki,kj->bij", W, X, X)
            s0 = W.sum(0) + 1e-9
            A[:, 1, 1] += 1e-3 * s0
            A[:, 2, 2] += rad_ridge * s0
            A[:, 0, 0] += 1e-9
            sol = np.linalg.solve(A, np.einsum("kb,ki,kb->bi", W, X, E)[:, :, None])[:, :, 0]
            D[j], D1[j] = sol[:, 0], sol[:, 2]
        M.D = D
        if rad_ridge is not None:
            M.D1, M.R0 = D1, R0
    M.meta = {"specimens": len(items), "bw": bw, "iters": iters, "rad_ridge": rad_ridge, "truth_min": float(t.min()), "truth_max": float(t.max())}
    return M


DEFAULT_FILE = Path(__file__).resolve().parent / "data" / "cone_server_templates.npz"
FILE_1P = Path(__file__).resolve().parent / "data" / "cone_server_templates_1p.npz"      # learned from one-pass runs
