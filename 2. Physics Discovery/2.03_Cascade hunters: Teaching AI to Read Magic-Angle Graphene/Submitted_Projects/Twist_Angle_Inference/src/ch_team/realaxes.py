"""A - template-free gate axis for real STM maps.  OWNER: A.

Why a separate path from `nuisance.fit_axes`: that fit was built for the organisers' generator and
leans on two things only the generator guarantees. Its lever-arm seed (`edge_scale`) assumes the gate
edges sit at nu = +-4, true only because `make_pseudo` clips there; and its refinement scores the
86 templates through the organisers' `Baseline`, which assumes the synthetic 188-row bias grid. On
real scans the first gives wong2020 13.29 V/nu (paper 9.48) and the second crashes on oh2021
(log entry 17).

Real scans usually run *past* nu = +-4, and there the flat bands are completely full or empty, so
the tip sees a band-insulator gap at the Fermi level: a deep, narrow dip in zero-bias conductance
versus gate. Two such dips give the gate map with no theory input at all:

    V_g(+-4) = v_cnp +- 4 dv + 16 c_nl   =>   dv = (V+ - V-) / 8 ,   v_cnp + 16 c_nl = (V+ + V-) / 2

The quadratic term cancels exactly in dv, so the lever arm needs no assumption about it. v_cnp is
reported with c_nl = 0 and that assumption is stated; the CNP dip is a separate cross-check.

Why it matters for the team: C's template-correlation axis search absorbs theory mismatch into the
lever arm on real data (it pushed wong2020 to its +15 % bound, 10.90 V/nu). An axis read off the
data alone cannot do that, so it is an independent check on the axes C uses for Task 3.

Caveat stated up front: the papers' own gate calibrations were most likely read off these same
features, so agreement with them is a consistency check with the authors' method, not an
independent ground truth.
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from scipy.ndimage import gaussian_filter1d

ZB_MEV = 3.0          # "zero bias" window, half-width
REF_MEV = 40.0        # reference window for the ratio; removes the setpoint / column scale
DEEP = 0.25           # a band-insulator dip suppresses zero-bias conductance below this ratio
CNP_MAX = 0.5         # charge neutrality: suppressed, but a semimetal, so shallower than a gap
MIN_SPAN = 0.5        # the nu = +-4 pair must span this share of the gate range
MIN_CONTRAST = 2.0    # median ratio must exceed MIN_CONTRAST * DEEP, or dips are not dips
KAPPA_FLOOR = 0.03    # V/mV: tip-gating estimator's systematic floor, from the deshear closure test


@dataclass
class GateAxis:
    v_minus4: Optional[float]          # gate voltage of the nu = -4 dip [V]
    v_plus4: Optional[float]           # gate voltage of the nu = +4 dip [V]
    dv_per_nu: Optional[float]
    v_cnp: Optional[float]             # (V+ + V-)/2, i.e. assumes c_nl = 0
    v_cnp_dip: Optional[float]         # deepest dip between the two edges: an independent CNP read
    sigma: dict = field(default_factory=dict)
    verdict: str = "refused"           # "supported" | "provisional" | "refused"
    reason: str = ""


def zero_bias_ratio(didv, bias, smooth_cols=1.0):
    """Zero-bias conductance over the mean in a wider window, per gate column, lightly smoothed."""
    D = np.clip(np.asarray(didv, float), 0, None)
    bias = np.asarray(bias, float)
    zb = D[np.abs(bias) <= ZB_MEV].mean(0)
    ref = D[np.abs(bias) <= REF_MEV].mean(0)
    r = zb / (ref + 1e-12)
    return gaussian_filter1d(r, smooth_cols) if smooth_cols else r


def _dips(r, gate):
    """Local minima below DEEP as (gate position, depth, half-width in V), sub-pixel refined."""
    out = []
    dg = float(np.median(np.diff(gate)))
    for i in range(1, len(r) - 1):
        if r[i] < DEEP and r[i] <= r[i - 1] and r[i] <= r[i + 1]:
            a, b, c = r[i - 1], r[i], r[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den > 1e-12 else 0.0
            off = float(np.clip(off, -0.5, 0.5))
            # half-width: extent of the contiguous run below the midpoint between dip and DEEP
            lvl = 0.5 * (b + DEEP)
            lo = i
            while lo > 0 and r[lo - 1] < lvl:
                lo -= 1
            hi = i
            while hi < len(r) - 1 and r[hi + 1] < lvl:
                hi += 1
            out.append((float(gate[i] + off * dg), float(b), 0.5 * (hi - lo + 1) * dg))
    return out


def fit_gate_axis(pe) -> GateAxis:
    """nu = +-4 band-insulator dips -> lever arm and CNP, with a verdict.

    Rules (frozen before the held-out panels were run; see lab log entry 18):
      * refuse if the map has no zero-bias contrast (median ratio < MIN_CONTRAST * DEEP): a
        gapped or averaged map has "dips" everywhere;
      * candidate edges are local minima below DEEP; a pair (V-, V+) must span at least MIN_SPAN
        of the gate range, since scans are taken around the flat-band region;
      * the pair must bracket a CNP: the zero-bias ratio must fall below CNP_MAX within 0.5 nu of
        the pair's midpoint;
      * among surviving pairs, the deepest (sum of the two dip depths) wins.
    A gate range that cannot contain both edges is refused, never fitted.
    """
    gate = np.asarray(pe["gate"], float)
    didv = np.asarray(pe["didv"], float)
    if gate[1] < gate[0]:
        gate, didv = gate[::-1], didv[:, ::-1]
    r = zero_bias_ratio(didv, pe["bias"])
    none = dict(v_minus4=None, v_plus4=None, dv_per_nu=None, v_cnp=None, v_cnp_dip=None)
    if np.median(r) < MIN_CONTRAST * DEEP:
        return GateAxis(**none, reason=f"no zero-bias contrast (median ratio {np.median(r):.2f})")
    dips = _dips(r, gate)
    span_g = gate[-1] - gate[0]

    best = None
    for i, (vm, dm, wm) in enumerate(dips):
        for vp, dp, wp in dips[i + 1:]:
            if vp - vm < MIN_SPAN * span_g:
                continue
            dv = (vp - vm) / 8.0
            mid = 0.5 * (vm + vp)
            win = np.abs(gate - mid) < 0.5 * dv
            if not win.any() or r[win].min() >= CNP_MAX:
                continue
            vc = float(gate[win][np.argmin(r[win])])
            score = -(dm + dp)
            if best is None or score > best[0]:
                best = (score, vm, vp, wm, wp, vc)
    if best is None:
        return GateAxis(**none, reason="no dip pair spans the scan and brackets a CNP; "
                                       "nu = +-4 not both in range or not resolved")
    _, vm, vp, wm, wp, vc = best
    dv = (vp - vm) / 8.0
    v_cnp = 0.5 * (vm + vp)
    s_edge = np.hypot(wm, wp)
    sig = dict(dv_per_nu=float(s_edge / 8.0), v_cnp=float(s_edge / 2.0),
               cnp_offset_nu=float((vc - v_cnp) / dv))
    # supported: both edges sharp (half-width < 0.25 nu) and the CNP dip within 0.25 nu of the
    # midpoint; provisional otherwise
    sharp = max(wm, wp) < 0.25 * dv
    centred = abs(vc - v_cnp) < 0.25 * dv
    verdict = "supported" if sharp and centred else "provisional"
    reason = (f"edge half-widths {wm:.2f}/{wp:.2f} V ({max(wm, wp) / dv:.2f} nu), "
              f"CNP dip {sig['cnp_offset_nu']:+.2f} nu from the midpoint")
    return GateAxis(vm, vp, float(dv), float(v_cnp), vc, sig, verdict, reason)


# ----------------------------------------------------------------------------- tip gating
@dataclass
class TipGating:
    kappa: Optional[float]             # gate shift per bias [V per mV]: features sit at V_g = c + kappa*V_b
    sigma: Optional[float]
    per_edge: dict = field(default_factory=dict)   # edge -> (slope, standard error, rows used)
    verdict: str = "refused"
    reason: str = ""


def _edge_slope(D, bias, gate, v_edge, half, bias_lim=12.0, deep=0.3):
    """Least-squares slope of the gap-centre gate position against bias, near one edge."""
    win = np.abs(gate - v_edge) < half
    rows = [(b, gate[win][np.argmin(D[i, win])], D[i, win].min())
            for i, b in enumerate(bias) if abs(b) <= bias_lim]
    b, vg, dep = map(np.array, zip(*rows))
    ok = dep < deep
    if ok.sum() < 6:
        return None
    s, c = np.polyfit(b[ok], vg[ok], 1)
    res = vg[ok] - (c + s * b[ok])
    se = np.sqrt(np.sum(res ** 2) / (ok.sum() - 2) / np.sum((b[ok] - b[ok].mean()) ** 2))
    return float(s), max(float(se), 1e-6), int(ok.sum())     # floor: a perfect line has se = 0


def fit_tip_gating(pe, axis: GateAxis = None) -> TipGating:
    """Tip-induced gating, read off the tilt of the nu = +-4 band-insulator gaps against bias.

    The tip acts as a second gate, so the effective gate is V_g + kappa*V_b and every
    fixed-filling feature becomes a tilted line in the (V_b, V_g) map. This is a shear of the whole
    map. The organisers' generator does not contain it: its gamma_tip term shifts energy in
    proportion to filling, which leaves a vertical (fixed-filling) line where it is, so it cannot
    represent the tilt and any template fit has to absorb it elsewhere.

    Both edges are measured independently; kappa is their inverse-variance mean. Verdicts:
    "unresolved" if |kappa| < 2 * KAPPA_FLOOR (the closure test - deshear, then re-measure -
    leaves residuals up to ~0.03 V/mV, so smaller tilts are not distinguishable from zero and must
    not be corrected); otherwise "supported" if the two edges agree within 3 combined standard
    errors, "provisional" if they do not or only one edge is usable.
    """
    axis = axis or fit_gate_axis(pe)
    if axis.dv_per_nu is None:
        return TipGating(None, None, verdict="refused", reason="no gate axis: " + axis.reason)
    gate = np.asarray(pe["gate"], float); didv = np.asarray(pe["didv"], float)
    bias = np.asarray(pe["bias"], float)
    if gate[1] < gate[0]:
        gate, didv = gate[::-1], didv[:, ::-1]
    from scipy.ndimage import gaussian_filter
    D = np.clip(didv, 0, None)
    D = gaussian_filter(D / (D[np.abs(bias) <= REF_MEV].mean(0, keepdims=True) + 1e-12), (1, 1))
    half = 0.6 * axis.dv_per_nu
    edges = {}
    for name, v in (("nu-4", axis.v_minus4), ("nu+4", axis.v_plus4)):
        r = _edge_slope(D, bias, gate, v, half)
        if r is not None:
            edges[name] = r
    if not edges:
        return TipGating(None, None, verdict="refused", reason="no edge has 6 rows with a resolved gap")
    s = np.array([e[0] for e in edges.values()]); se = np.array([e[1] for e in edges.values()])
    w = 1 / se ** 2
    kappa, sig = float(np.sum(w * s) / np.sum(w)), float(1 / np.sqrt(np.sum(w)))
    if abs(kappa) < 2 * KAPPA_FLOOR:
        return TipGating(kappa, sig, edges, "unresolved",
                         f"|kappa| below 2 x {KAPPA_FLOOR} V/mV floor; do not deshear")
    if len(edges) == 1:
        return TipGating(kappa, sig, edges, "provisional", "one edge only")
    z = abs(s[0] - s[1]) / np.hypot(se[0], se[1])
    verdict = "supported" if z < 3 else "provisional"
    return TipGating(kappa, sig, edges, verdict, f"edges agree to {z:.1f} combined s.e.")


def deshear(pe, kappa):
    """Undo tip gating: resample so every fixed-filling feature is vertical again.

    Output column j at bias V_b holds the input at gate V_g[j] + kappa*V_b (linear interpolation;
    NaN-free: outside the scan the edge column is held). Returns a new pe; the input is untouched.
    """
    gate = np.asarray(pe["gate"], float); didv = np.asarray(pe["didv"], float)
    bias = np.asarray(pe["bias"], float)
    flip = gate[1] < gate[0]
    if flip:
        gate, didv = gate[::-1], didv[:, ::-1]
    out = np.empty_like(didv)
    for i, b in enumerate(bias):
        out[i] = np.interp(gate + kappa * b, gate, didv[i])
    if flip:
        gate, out = gate[::-1], out[:, ::-1]
    new = dict(pe)
    new["gate"], new["didv"] = gate, out
    return new
