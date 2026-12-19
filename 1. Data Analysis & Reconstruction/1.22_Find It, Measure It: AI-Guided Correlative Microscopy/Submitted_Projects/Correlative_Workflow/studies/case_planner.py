"""Synthetic case (a): does the information/cost greedy plan beat the baselines?

World with known truth, richer than the planner's model:
- 100 blocks; phase by Zn fraction m: 37% Zn-rich, and 15% of blocks mixed (m between 0.2 and 0.8);
- roughness: log r with heavy tail (t with 4 degrees, variance 1); the planner assumes Gaussian;
- cheap and free channel (relief via BSD) with correlation ρ with log r. The planner does not know ρ:
  estimates from already purchased pairs, shrunk, from 5 pairs;
- the phase does not appear in the cheap channel.
Request: Zn-rich blocks with log r above τ (upper quartile of the model).
Actions: EDS unit on the block (0.5 s; d' = 3.4, counts of one pixel with full time; up to 9 per block);
AFM window on the block (60 s; noise 0.3 in log r; up to 2 per block). Noises are common to all policies.
Metric: Brier score of membership to the request, averaged over time until full characterization (lower is better);
also mean F1 and time until F1 ≥ 0.9.

Criterion, written before running (20 seeds, paired comparisons per seed):
- null control (ρ = 0, known phase, AFM only and no noise): greedy ties with random order, that is,
  the 10% to 90% range of the paired difference contains zero;
- miniature hypothesis 7, at the measured ρ (0.45): greedy beats the best baseline in at least 80% of
  seeds; otherwise the best baseline becomes the standard plan, and greedy becomes the alternative to confirm in replay;
- cost-blind: if it beats cost-aware greedy in more than half the seeds, the program adopts the better of the two;
- multiple EDS times at once (1, 2, 4 or 8 units): enter the program if they beat single step in at
  least 80% of the seeds.

usage: python case_planner.py
"""

import io
import sys

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

N, PI_ZN, D_EDS, C_EDS, C_AFM, S_AFM = 100, 0.37, 3.4, 0.5, 60.0, 0.3
MAX_EDS, MAX_AFM, LO_MAX = 9, 2, 30.0
TAU = norm.ppf(0.75)
T_MAX = N * (MAX_EDS * C_EDS + C_AFM)
GRID = np.arange(0.0, T_MAX, 10.0)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(24)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
SEEDS = range(20)
POLICIES = ["greedy", "greedy, several dwell times", "cost-blind", "heuristic", "saliency", "random", "full_raster"]
BASELINES = ["heuristic", "saliency", "random", "full_raster"]


def H(p):
    """Binary entropy in bits for a probability p, clipped to avoid log(0)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def world(seed, rho, control=False):
    """Generate synthetic world data.

    Returns a dict with keys:
    - m: phase (1 for Zn-rich, else 0; 0.2–0.8 for mixed blocks)
    - lr: log roughness
    - b: cheap channel (BSD relief) correlated with lr by rho
    - target: boolean mask satisfying the request (Zn-rich and lr > TAU)
    - e_eds: EDS noise array (N × MAX_EDS)
    - e_afm: AFM noise array (N × MAX_AFM)

    If control is True, all blocks are Zn-rich (m = 1) to test null control.
    """
    rng = np.random.default_rng(seed)
    m = (rng.random(N) < PI_ZN).astype(float)
    mix = rng.random(N) < 0.15
    m[mix] = rng.uniform(0.2, 0.8, mix.sum())
    lr = rng.standard_t(4, N) / np.sqrt(2)
    b = rho * lr + np.sqrt(1 - rho**2) * rng.standard_normal(N)
    if control:
        m[:] = 1.0
    return dict(
        m=m,
        lr=lr,
        b=b,
        target=(m > 0.5) & (lr > TAU),
        e_eds=rng.standard_normal((N, MAX_EDS)),
        e_afm=rng.standard_normal((N, MAX_AFM)),
    )


class EvidenceState:
    """Maintain belief state and update it with EDS / AFM actions."""

    def __init__(self, w, s_afm, known_phase):
        self.w, self.s, self.t = w, s_afm, 0.0
        self.lo = np.full(N, LO_MAX if known_phase else logit(PI_ZN))
        self.ne, self.na, self.total = np.zeros(N, int), np.zeros(N, int), np.zeros(N)

    def post(self):
        """Return (pz, mu, v): posterior phase prob, roughness mean and variance."""
        k = self.na > 0
        n = int(k.sum())
        rh = 0.0
        if n >= 5:
            r = np.corrcoef(self.w["b"][k], self.total[k] / self.na[k])[0, 1]
            rh = float(np.nan_to_num(r)) * n / (n + 10)
        v0 = 1 - rh**2
        v = 1 / (1 / v0 + self.na / self.s**2)
        mu = v * (rh * self.w["b"] / v0 + self.total / self.s**2)
        return expit(self.lo), mu, v

    def p_target(self):
        """Probability each block satisfies the request."""
        pz, mu, v = self.post()
        return pz * norm.sf((TAU - mu) / np.sqrt(v))

    def eds(self, i, k):
        """Apply k EDS units to block i (clipped to MAX_EDS)."""
        j0 = self.ne[i]
        j1 = min(j0 + k, MAX_EDS)
        L = (j1 - j0) * D_EDS**2 * (self.w["m"][i] - 0.5) + D_EDS * self.w["e_eds"][i, j0:j1].sum()
        self.lo[i] = np.clip(self.lo[i] + L, -LO_MAX, LO_MAX)
        self.ne[i] = j1
        self.t += (j1 - j0) * C_EDS

    def afm(self, i):
        """Apply one AFM window to block i."""
        self.total[i] += self.w["lr"][i] + self.s * self.w["e_afm"][i, self.na[i]]
        self.na[i] += 1
        self.t += C_AFM


def eig_eds(pz, pr, k):
    """Expected information gain (bits) from k EDS units, given phase and request probs."""
    d2 = k * D_EDS**2
    lo = logit(np.clip(pz, 1e-12, 1 - 1e-12))
    eh = sum(
        weight * (WEIGHTS[:, None] * H(expit(lo + s * d2 / 2 + np.sqrt(d2) * NODES[:, None]) * pr)).sum(0)
        for s, weight in ((1.0, pz), (-1.0, 1 - pz))
    )
    return H(pz * pr) - eh


def eig_afm(pz, mu, v, s):
    """Expected information gain (bits) from one AFM window."""
    K = v / (v + s**2)
    mu2 = mu + K * np.sqrt(v + s**2) * NODES[:, None]
    pr2 = norm.sf((TAU - mu2) / np.sqrt(np.maximum((1 - K) * v, 1e-12)))
    return H(pz * norm.sf((TAU - mu) / np.sqrt(v))) - (WEIGHTS[:, None] * H(pz * pr2)).sum(0)


def greedy(estimates, phase, cost=True, kg=False):
    """Choose the next action by maximizing expected information gain per cost.

    Returns a tuple (kind, i, k) or None if no action is worthwhile.
    kind is "eds" or "afm", i is block index, k is number of EDS units (1 for AFM).
    If kg is True, consider EDS batch sizes 1,2,4,8.
    """
    pz, mu, v = estimates.post()
    pr = norm.sf((TAU - mu) / np.sqrt(v))
    p = pz * pr
    pending = (p > 0.05) & (p < 0.95)
    options = []
    if phase:
        for k in (1, 2, 4, 8) if kg else (1,):
            val = eig_eds(pz, pr, k) / (k * C_EDS if cost else 1.0)
            val = np.where(pending & (estimates.ne + k <= MAX_EDS), val, -np.inf)
            i = int(np.argmax(val))
            options.append((val[i], "eds", i, k))
    val = np.where(
        pending & (estimates.na < MAX_AFM),
        eig_afm(pz, mu, v, estimates.s) / (C_AFM if cost else 1.0),
        -np.inf,
    )
    i = int(np.argmax(val))
    options.append((val[i], "afm", i, 1))
    best = max(options, key=lambda o: o[0])
    return best[1:] if np.isfinite(best[0]) and best[0] > 1e-9 else None


def fixed_policy(estimates, order, phase, zn_only=False, eds_first=False):
    """Generator yielding actions following a fixed block order.

    If zn_only is True, skip AFM for blocks with negative EDS log-odds.
    If eds_first is True, perform all EDS on each block before AFM.
    """
    if eds_first:
        if phase:
            for i in order:
                yield "eds", i, MAX_EDS
        for i in order:
            yield "afm", i, 1
        return
    for i in order:
        if phase:
            yield "eds", i, MAX_EDS
            if zn_only and estimates.lo[i] < 0:
                continue
        yield "afm", i, 1


def run_policy(w, name, phase, s_afm, seed):
    """Run a policy on world w, return tuple (mean Brier, mean F1, time to F1≥0.9, total time)."""
    estimates = EvidenceState(w, s_afm, known_phase=not phase)
    order_b, order_r = np.argsort(-w["b"]), np.random.default_rng(1000 + seed).permutation(N)
    if name in ("greedy", "greedy, several dwell times", "cost-blind"):

        def next_action():
            return greedy(estimates, phase, cost=name != "cost-blind", kg=name == "greedy, several dwell times")
    else:
        gen = {
            "heuristic": lambda: fixed_policy(estimates, order_b, phase, zn_only=True),
            "saliency": lambda: fixed_policy(estimates, order_b, phase),
            "random": lambda: fixed_policy(estimates, order_r, phase),
            "full_raster": lambda: fixed_policy(estimates, np.arange(N), phase, eds_first=True),
        }[name]()

        def next_action():
            return next(gen, None)

    brier, f1 = np.empty(len(GRID)), np.empty(len(GRID))
    g = 0

    def fill_until(until):  # grid points before `until` get the current state (before the action)
        nonlocal g
        if g < len(GRID) and GRID[g] < until:
            p, a = estimates.p_target(), w["target"]
            pred = p > 0.5
            tp, fp, fn = np.sum(pred & a), np.sum(pred & ~a), np.sum(~pred & a)
            b_ = np.mean((p - a) ** 2)
            f_ = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
            while g < len(GRID) and GRID[g] < until:
                brier[g], f1[g] = b_, f_
                g += 1

    while estimates.t < T_MAX:
        action = next_action()
        if action is None:
            break
        kind, i, k = action
        fill_until(estimates.t + (min(k, MAX_EDS - estimates.ne[i]) * C_EDS if kind == "eds" else C_AFM))
        if kind == "eds":
            estimates.eds(i, k)
        else:
            estimates.afm(i)
    fill_until(np.inf)
    t90 = GRID[np.argmax(f1 >= 0.9)] if (f1 >= 0.9).any() else np.nan
    return brier.mean(), f1.mean(), t90, estimates.t


def band(x, fmt="{:.4f}"):
    """Format median and 10–90 percentile interval."""
    q = np.nanpercentile(x, [10, 50, 90])
    return f"{fmt.format(q[1])} [{fmt.format(q[0])}; {fmt.format(q[2])}]"


if __name__ == "__main__":
    print(
        f"{N} blocks; EDS {C_EDS} s per unit (d' {D_EDS}), AFM {C_AFM} s (noise {S_AFM}); "
        f"full characterization {T_MAX:.0f} s; 20 seeds; values: median [10%; 90%]"
    )
    ctl = {p: [run_policy(world(s, 0.0, control=True), p, False, 1e-3, s) for s in SEEDS] for p in ("greedy", "random")}
    d = np.array([a[0] - b[0] for a, b in zip(ctl["greedy"], ctl["random"])])
    q = np.percentile(d, [10, 50, 90])
    print(
        f"\n[null control] mean Brier score, greedy − random: {q[1]:+.4f} [{q[0]:+.4f}; {q[2]:+.4f}] → "
        + ("ties: passes" if q[0] <= 0 <= q[2] else "does not tie: look for leakage")
    )

    for rho in (0.0, 0.45, 0.8):
        R = {p: np.array([run_policy(world(s, rho), p, True, S_AFM, s) for s in SEEDS]) for p in POLICIES}
        print(f"\n[ρ = {rho}] mean Brier | mean F1 | time until F1 ≥ 0.9 (s) | time spent (s)")
        for p in POLICIES:
            a = R[p]
            print(
                f"  {p}: {band(a[:, 0])} | {band(a[:, 1], '{:.3f}')} | "
                f"{band(a[:, 2], '{:.0f}')} | {np.median(a[:, 3]):.0f}"
            )
        g = R["greedy"][:, 0]
        best = min(BASELINES, key=lambda b: np.median(R[b][:, 0]))
        vb = np.mean(g < R[best][:, 0])
        vc = np.mean(R["cost-blind"][:, 0] < g)
        vk = np.mean(R["greedy, several dwell times"][:, 0] < g)
        print(
            f"  greedy beats the best baseline ({best}) in {vb:.0%} of seeds; "
            f"cost-blind beats greedy in {vc:.0%}; multiple times beats single step in {vk:.0%}"
        )
        if rho == 0.45:
            print(
                "  verdict H7 in miniature: "
                + (
                    "greedy remains as standard plan"
                    if vb >= 0.8
                    else f"baseline “{best}” becomes the standard plan; greedy becomes the alternative to confirm in replay"
                )
            )
            print("  verdict cost: " + ("adopt the better of the two" if vc > 0.5 else "keep cost-aware greedy"))
            print("  verdict multiple times: " + ("enters the program" if vk >= 0.8 else "does not enter"))
