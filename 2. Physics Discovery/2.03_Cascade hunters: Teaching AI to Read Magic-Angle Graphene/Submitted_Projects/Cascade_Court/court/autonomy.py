"""Self-driving STS: the Court chooses which gate voltage to measure next, and stops when it has seen enough.

The virtual instrument is the organisers' forward model (cascade_hunters.forward.make_pseudo). A pseudo-experiment
is drawn once, in full, and one "measurement" reveals one gate column of it: one dI/dV spectrum at one gate
voltage. After every spectrum the Court refits all 86 grid cascades on the columns measured so far, with the same
bounded search as the scored task. The instrument's gate calibration is not given: only the nominal lever arm,
with the challenge's error ranges for offset, lever arm and non-linearity (known_window=False, the default). The
policy may pick any gate at which the virtual instrument has a spectrum.

Where to measure next: for each gate not yet measured, every plausible cascade predicts the spectrum there under
its own best gate map and bias shift. For small Gaussian noise, the information a measurement brings about which
cascade is true is proportional to the posterior-weighted spread of those predictions. With unit spectra t_k and
weights p_k that spread is D(g) = 1 - |sum_k p_k t_k(g)|^2. The next spectrum is taken where D is largest.

When to stop: as soon as the answer's own posterior probability of a near hit reaches a set level (0.95). The
temperature was calibrated on whole maps; the near-hit check on held-out sessions says whether that stays honest
on partial maps.
"""
import numpy as np
from .match import nu_of_gate, nearest_rows
from .posterior import posterior, decide

NEAR_T, NEAR_E = 0.021, 1.0001


def near(a, b):
    return abs(a[0] - b[0]) <= NEAR_T and abs(a[1] - b[1]) <= NEAR_E and abs(a[2] - b[2]) < 1e-6


def exact(a, b):
    return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 and abs(a[2] - b[2]) < 1e-6


def predict(bank, info, ci, gates):
    """Unit spectra (nV, G) that cascade ci predicts at the given gates, under its own best-fit nuisance."""
    nu = nu_of_gate(np.asarray(gates, float), info["V_cnp"], info["dV"], info["c_nl"])
    nr = bank.nu_rows[ci]
    rows = nearest_rows(nr, nu)
    return bank.template(ci, info["variant"], rows, info["dE0"] + info["gamma"] * nr[rows])


def disagreement(bank, fit, p, gates, pmin=1e-3, kmax=24):
    """D(g) = 1 - |sum_k w_k t_k(g)|^2 over the plausible cascades (weights renormalised over those kept)."""
    order = np.argsort(-p)
    keep = [int(k) for k in order[:kmax] if p[k] >= pmin and fit["info"][k] is not None]
    if not keep:
        keep = [int(order[0])]
    w = p[keep] / p[keep].sum()
    mean = None
    for wk, k in zip(w, keep):
        t = predict(bank, fit["info"][k], k, gates)
        mean = wk * t if mean is None else mean + wk * t
    return 1.0 - (mean * mean).sum(0)


def coarse_to_fine(n):
    """Non-adaptive order of n gate indices whose every prefix is close to uniform (van der Corput, base 2):
    1/2, 1/4, 3/4, 1/8, 3/8, ... and the two ends last."""
    order, seen = [], set()
    level = 1
    while len(order) < n - 2 and level < 12:
        den = 2 ** level
        for num in range(1, den, 2):
            i = int(round(num / den * (n - 1)))
            if 0 < i < n - 1 and i not in seen:
                seen.add(i)
                order.append(i)
        level += 1
    order += [i for i in range(n) if i not in seen]
    return order


def run_session(matcher, item, labels, truth, T, policy, budget, init=3, eval_at=None, stop_p=0.95, keep_trace=False,
                keep_L=False, known_window=False):
    """One measurement session on one pseudo-experiment. policy: 'agent', 'c2f' or 'sweep'.
    Returns, for every number of spectra n at which the Court refitted, its answer, P(near), and correctness."""
    bank = matcher.bank
    gates, didv, bias = np.asarray(item["gate"], float), np.asarray(item["didv"], float), item["bias"]
    n_all = len(gates)
    c2f = coarse_to_fine(n_all)
    if policy == "sweep":
        plan = list(range(n_all))
    else:
        plan = list(c2f)
    measured = plan[:init]
    steps, trace = [], []
    while True:
        n = len(measured)
        must_fit = policy == "agent" or eval_at is None or n in eval_at or n >= budget
        if must_fit:
            if known_window:     # the accessible window (nu = +-3.9) is known: it pins the gate calibration
                fit = matcher.fit(didv[:, measured], bias, gates[measured], kept=True, avail=gates)
            else:                # only the nominal gate calibration is known, within the challenge's error ranges
                fit = matcher.fit(didv[:, measured], bias, gates[measured], kept=False)
            p = posterior(fit["L"], T)
            d = decide(p, labels)
            ans = (d["theta"], d["eps"], d["w0w1"])
            steps.append(dict(n=n, p_near=d["p_near"], near=bool(near(ans, truth)), exact=bool(exact(ans, truth)),
                              answer=ans))
            if keep_L:
                steps[-1]["L"] = [float(x) if np.isfinite(x) else None for x in fit["L"]]
        if n >= budget or n >= n_all:
            break
        rest = [j for j in range(n_all) if j not in measured]
        if policy == "agent":
            D = disagreement(bank, fit, p, gates[rest])
            nxt = rest[int(np.argmax(D))]
            if keep_trace:
                Dfull = np.full(n_all, np.nan)
                Dfull[rest] = D
                top = np.argsort(-p)[:5]
                trace.append(dict(n=n, next=int(nxt), D=Dfull, measured=list(map(int, measured)),
                                  top=[(int(k), float(p[k])) for k in top], p_near=d["p_near"], answer=ans))
        else:
            nxt = next(j for j in plan if j not in measured)
        measured.append(nxt)
    stop = next((s for s in steps if s["p_near"] >= stop_p), None)
    return dict(steps=steps, stop=stop, order=list(map(int, measured)), trace=trace)
