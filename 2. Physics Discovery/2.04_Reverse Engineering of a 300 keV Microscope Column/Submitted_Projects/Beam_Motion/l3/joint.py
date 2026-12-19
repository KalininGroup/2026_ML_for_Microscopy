"""J5G condenser update using frozen team calibration and an independent public-design transfer.

Input data are generated in this invocation. The 68 log ratios are a model-specific
constraint. Their continuation scale is not a physical camera calibration.
"""
import math
import copy
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import least_squares
from .protocol import KEYS,LENSES,prior_sigma
from .transport import STEPS
from emtwin.MicroscopeBuilder import build, load_tree
from emtwin.RaySim import RaySim
import tem_twin3

Q_E, M_E, C_L = 1.602176634e-19, 9.1093837015e-31, 299792458.0   # emtwin RaySim constants
EPS = Q_E / (2 * M_E * C_L ** 2)
ETA = math.sqrt(Q_E / (2 * M_E))

Z0 = 0.300
LENSES = ("c1_lens", "c2_lens", "c3_lens")


@njit(cache=False, fastmath=False)
def _rk4(x0, v0, z0, dz, n, P, P1, P2, F, A):
    """P, P1, P2: phi, phi', phi'' on the half-step grid (2n+1); F: lens shapes (nl, 2n+1); A: amplitudes (ns, nl).
    Returns x at the end for every setting."""
    ns, nl = A.shape
    out = np.empty(ns)
    for s in range(ns):
        x = x0
        v = v0
        for i in range(n):
            # coefficients at z_i, z_i + dz/2, z_i + dz
            k = 2 * i
            c1 = np.empty(3)
            c2 = np.empty(3)
            for j in range(3):
                idx = k + j
                ph = P[idx]
                phh = ph * (1.0 + EPS_ * ph)
                gam = 1.0 + 2.0 * EPS_ * ph
                B = 0.0
                for l in range(nl):
                    B += A[s, l] * F[l, idx]
                c1[j] = gam * P1[idx] / (2.0 * phh)
                c2[j] = (gam * P2[idx] + ETA2_ * B * B) / (4.0 * phh)
            # x' = v ; v' = -c1 v - c2 x
            k1x = v
            k1v = -c1[0] * v - c2[0] * x
            xa = x + 0.5 * dz * k1x
            va = v + 0.5 * dz * k1v
            k2x = va
            k2v = -c1[1] * va - c2[1] * xa
            xb = x + 0.5 * dz * k2x
            vb = v + 0.5 * dz * k2v
            k3x = vb
            k3v = -c1[1] * vb - c2[1] * xb
            xc = x + dz * k3x
            vc = v + dz * k3v
            k4x = vc
            k4v = -c1[2] * vc - c2[2] * xc
            x = x + dz / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + dz / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        out[s] = x
    return out


EPS_ = EPS
ETA2_ = ETA * ETA


class FastOmega:
    """log Omega ratios for settings (c1, c2, c3, d1, d2, d3) under a parameter dict {(element, key): value}."""


    def __init__(self,nominal,n_steps=6000):
        # RaySim and its scope are newly constructed from the installed public design.
        asset=Path(tem_twin3.__file__).resolve().parent.parent/"nexus"/"titan_3217_tem.yaml"
        rs=RaySim(build(load_tree(str(asset))),rtol=1.e-8)
        matrix=rs.transfer(0.,Z0)["M_kin"]
        self.x0,self.v0=float(matrix[0,2]),float(matrix[2,2])
        self.steps=STEPS
        self.B_nom={n:nominal[n]["peak_field_T_at_1"] for n in LENSES}
        self.base={(n,k):0. if k=="hysteresis" else nominal[n][k] for n,k in KEYS}
        self.n=n_steps

    def axial(self, z):
        U0 = np.full_like(z, 4500.0); U1 = np.zeros_like(z); U2 = np.zeros_like(z)
        for zs, d, dU, K in self.steps:
            u = (z - zs) / d
            full = u >= K
            mid = (u > -K) & ~full
            T = np.tanh(u[mid]); s2 = 1 - T * T
            U0 = U0 + dU * full
            U0[mid] += dU * 0.5 * (1 + T)
            U1[mid] += dU * 0.5 * s2 / d
            U2[mid] += dU * (-T * s2) / (d * d)
        return U0, U1, U2

    def log_omega(self, theta, settings):
        """theta: {(el, key): value} for the 13 condenser-block keys (others nominal). settings: array (ns, 6)."""
        g = lambda el, k: theta.get((el, k), self.base[(el, k)])
        z_ap = g("c2_aperture", "z_mm") * 1e-3
        n = self.n
        dz = (z_ap - Z0) / n
        z = Z0 + 0.5 * dz * np.arange(2 * n + 1)
        P, P1, P2 = self.axial(z)
        F = np.zeros((3, 2 * n + 1))
        A = np.zeros((len(settings), 3))
        S = np.asarray(settings, float)
        for l, el in enumerate(LENSES):
            zc, a, K = g(el, "z_mm") * 1e-3, g(el, "half_width_mm") * 1e-3, 20.0
            gK = 1.0 / (1.0 + K * K)
            s = z - zc
            F[l] = np.where(np.abs(s) < K * a, (a * a / (a * a + s * s) - gK) / (1.0 - gK), 0.0)
            h = g(el, "hysteresis")
            A[:, l] = self.B_nom[el] * S[:, l] * g(el, "gain") * (1.0 + h * S[:, 3 + l])
        x = _rk4(self.x0, self.v0, Z0, dz, n, P, P1, P2, F, A)
        R = 0.5 * 70e-6
        return np.log(math.pi * R * R / (x * x))



class Model:
    def __init__(self,nom):
        self.fo = FastOmega(nom)
        self.keys = KEYS
        self.base = np.array([self.fo.base[k] for k in self.keys])
        self.prior = np.array([prior_sigma(k[1], nom[k[0]]) for k in self.keys])

    def theta(self, u):
        return {k: b + ui * p for k, b, ui, p in zip(self.keys, self.base, u, self.prior)}

    def pred(self, u, des):
        S = np.vstack([[1, 1, 1, 1, 1, 1], des])
        lo = self.fo.log_omega(self.theta(u), S)
        return lo[1:] - lo[0]


def jac_pred(model, u, des, h=1e-4):
    """Central differences in prior units (model rounding ~1e-13, curvature O(1): error ~1e-8)."""
    cols = []
    for i in range(len(u)):
        e = np.zeros(len(u)); e[i] = h
        cols.append((model.pred(u + e, des) - model.pred(u - e, des)) / (2 * h))
    return np.array(cols).T



# Aggregate calibration constants only, derived from the two frozen team tables.
from .protocol import PARAMS
CAL = dict(zip(PARAMS, [0.03406323606861861,-0.0003854365928203381,0.0003854459498988841,2.2860482415009942e-7,-0.01915306267473783,-0.0007067458614589895,0.0006730328736293193,9.661538834662078e-9,-0.10021159817134286,-0.0008454837094734267,0.0008397045462542117,-0.000016742230732965584,0.039357724844070734,0.00008738754970848339,0.00002599817517548945,0.000016815637500474967,0.000661790346498492,-0.00042054555950584826,0.0004222044003257304,0.00003952315194748871,-0.03272084816632306,0.00015383186424162558,-0.0002021746335844234,0.00003804635266202339,-0.041631188661441505,-0.000009932458033522812,0.00009978628583661204,-0.000009172583281682774,-0.025340045189523153,0.00018542663490594218,0.000011128832659166315,-0.00001891703832092622,-0.04173913295010053,0.0008853899258598483,-0.00021152650203921437,-0.000008927631498399011,-0.12743909056488342,0.00002900290378851765,0.0008738147864155305,0.046000371525090726,0.000007016816701373585,-0.0007913345604814572,0.03839026088243096,0.000006410418687464701,-0.0007496809572928848,-0.021242233991361187,0.0000019264942420373137,0.000668329190911212,-0.020040192472774637,-0.0000014042356446748063,0.0005873029395731159,-0.03439517274201713] ,strict=True))
UCB = dict(zip(PARAMS, [0.6506732222618437,0.2929609074811853,0.3337768577817782,0.025774046045235078,0.800314813014329,0.25960295787339954,0.27600220085687566,0.0010566245411003927,0.6109486500232741,0.22159306702927348,0.24019072896148094,0.35019252845231436,0.4198137727223972,0.6627573168221332,0.6620759684880669,0.3187951050468144,0.27280578393880595,0.4283491976734555,0.48901420601501916,0.9278571327309271,0.5466253798180528,0.610154383762031,0.5350638166743593,0.7595842973501715,0.757933516502367,0.6715628194497153,0.5683600997168263,0.6814461894552516,0.6567879427152629,0.508360265105263,0.5026842535928704,0.4418960948361651,0.8273103671735482,0.6852077451481637,0.5418239730456046,0.6815470967038699,0.38395918773954,0.44122392730402643,0.2990290437189867,0.687360617723816,0.3711320882129775,0.4314927590899134,0.5559295224892125,0.31019856715645017,0.35640947525072936,0.8853495907671799,0.6667733829486839,0.5194520965065393,0.7250129715729577,0.5862156685988412,0.660289970867262,0.8147889674527105] ,strict=True))
REL = ("half_width_mm", "gain"); SIGS = [1e-6, 1e-7, 1e-8, 5e-9, 3e-9, 2e-9, 1e-9]; GUARD = 1e-5
N_CURRENT_READS = 68

def calibrate(sub):
    c = copy.deepcopy(sub)
    for (n, q), b in CAL.items():
        if n in c["estimates"] and q in c["estimates"][n]:
            x = c["estimates"][n][q]; x[0] = x[0] / (1 + b) if q in REL else x[0] - b
    return c

def postfit(sub, cur, nominal, force=False):
    fm = Model(nominal); keys = [tuple(k) for k in fm.keys]
    des, y = np.array(cur["design"]), np.array(cur["log_ratio"])
    if len(des) != N_CURRENT_READS or y.shape!=(N_CURRENT_READS,):
        raise ValueError("incomplete condenser measurements")
    vc = calibrate(sub); E = vc["estimates"]
    ur = np.array([(sub["estimates"][a][b][0] - c) / p for (a, b), c, p in zip(keys, fm.base, fm.prior)])
    rr = fm.pred(ur, des) - y; mis = float(np.sqrt(np.mean((rr - rr.mean()) ** 2)))
    info = dict(misfit=mis, guard_fired=bool(mis > GUARD))
    if info["guard_fired"] and not force:
        out = vc
    else:
        u3 = np.array([(E[a][b][0] - c) / p for (a, b), c, p in zip(keys, fm.base, fm.prior)])
        sd3 = np.array([E[a][b][1] / p for (a, b), p in zip(keys, fm.prior)])
        res = lambda v, nz: np.r_[(fm.pred(v, des) - y) / nz, (v - u3) / sd3]
        jac = lambda v, nz: np.vstack([jac_pred(fm, v, des) / nz, np.diag(1 / sd3)])
        u = u3.copy()
        for nz in SIGS:
            u = least_squares(res, u, jac=jac, args=(nz,), method="trf", max_nfev=200, xtol=1e-15, ftol=1e-15, gtol=1e-15).x
        Jt = jac(u, SIGS[-1]); sdu = np.sqrt(np.diag(np.linalg.inv(Jt.T @ Jt)))
        out = copy.deepcopy(vc)
        for (a, b), c, ui, si, p in zip(keys, fm.base, u, sdu, fm.prior):
            out["estimates"][a][b] = [float(c + ui * p), float(si * p)]
        for (a, b), f in UCB.items():
            if (a, b) not in keys and a in out["estimates"] and b in out["estimates"][a]: out["estimates"][a][b][1] *= f
        info["data_rms"] = float(np.sqrt(np.mean((fm.pred(u, des) - y) ** 2)))
    return out, info

