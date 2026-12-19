"""The Cascade Hunter: one pseudo-experiment in, (theta, eps, w0/w1) with sigmas out.

    propose (table search on all cascades [+ CNN]) -> exact fit of the shortlist -> refit the best two with a second,
    finer pass if the best misfit per column > bad_fit (2e-4) -> widen the shortlist (k -> 20 -> 40 -> all) if it is
    still > widen_above (1e-3; wrong cascades sit at >= 3e-3 in our benches, true ones at <= 2e-4)
    -> calibrated probabilities -> near-mass decision

Only the current channel is fitted: it carries no additive noise in the generator (checks.py g0), so the misfit of
the true cascade goes to zero and a bad best fit means a failed fit, not noise.
"""
import time
import numpy as np
from ..io import theory_index, load_theory
from .._pseudoexp import Grid
from .render import Operator
from .fit import fit, GAMMA_STARTS
from .propose import TableProposer, CNNProposer, shortlist
from .decide import probabilities, decide, near_matrix, load_calibration
from .nuisance import to_params
from .._pseudoexp import gate_to_nu

GRID_STEP = 1.0              # V, gate step of the Wong 2020 low-resolution grid used by the generator


class Hunter:
    def __init__(self, k=10, widen=(20, 40, None), bad_fit=2e-4, widen_above=1e-3, cnn=None, calibration=None, edge_prior=False,
                 names=None, verbose=False, rescue_k=24):
        self.index = [r for r in theory_index() if names is None or r["name"] in names]
        self.names = [r["name"] for r in self.index]
        self.byname = {r["name"]: r for r in self.index}
        self.ops = {n: Operator(load_theory(n)) for n in self.names}
        self.A = near_matrix(self.index)
        self.table = TableProposer(self.ops)
        self.cnn = CNNProposer(cnn, self.names) if cnn else None
        self.cal = load_calibration(calibration) if isinstance(calibration, (str, type(None))) else calibration
        self.k, self.widen, self.bad_fit, self.widen_above = k, widen, bad_fit, widen_above
        self.edge_prior, self.verbose, self.rescue_k = edge_prior, verbose, rescue_k

    # - edge prior (ablation, off by default)
    def _edge_penalty(self, name, fitq, gate):
        """Generator artefact: columns outside the true cascade's filling range are removed. Penalise a fit whose
        gate map would keep a missing neighbour column, or whose outer columns fall outside its range."""
        p = to_params(fitq); numax = self.byname[name]["nu_max"]
        g = np.asarray(gate)
        outer = np.array([g[0] - GRID_STEP, g[-1] + GRID_STEP])
        nu_out = gate_to_nu(outer, p["V_cnp"], p["dV_per_nu"], p["c_nl"])
        nu_in = gate_to_nu(g[[0, -1]], p["V_cnp"], p["dV_per_nu"], p["c_nl"])
        pen = 0.0
        full = Grid.like("wong2020-low").gate
        for o, inside, edge in ((nu_out[0], nu_in[0], g[0] > full[0] + 1e-6),
                                (nu_out[1], nu_in[1], g[-1] < full[-1] - 1e-6)):
            if edge and abs(o) <= numax + 1e-9:
                pen += 1.0
            if abs(inside) > numax + 0.1:
                pen += 1.0
        return pen

    # - rescue of a map with no convincing fit
    def rescue(self, fits, y, gate, log):
        """No cascade fitted below widen_above: refit the rescue_k best (first-pass misfit) from tip-gating starts
        (fit.GAMMA_STARTS), then the finer second pass on the best two. Keeps a refit only if it is better."""
        order = sorted(fits, key=lambda n: fits[n].per_column)[: self.rescue_k]
        for n in order:
            f2 = fit(self.ops[n], y, gate, second_pass=False, starts=GAMMA_STARTS)
            self.ops[n].clear()
            if f2.misfit < fits[n].misfit:
                fits[n] = f2
        for n in sorted(order, key=lambda n: fits[n].per_column)[:2]:
            f2 = fit(self.ops[n], y, gate, second_pass=True, starts={"from-rescue": fits[n].q})
            self.ops[n].clear()
            if f2.misfit < fits[n].misfit:
                fits[n] = f2
        best = min(fits, key=lambda n: fits[n].per_column)
        log.append(dict(k="rescue", n_fitted=len(order), best=best, best_misfit=fits[best].per_column))
        return fits, best

    # - main
    def predict(self, current, gate, didv=None):
        t0 = time.time()
        y = np.asarray(current, float); gate = np.asarray(gate, float)
        sets = [self.table.scores(y, gate)]
        if self.cnn is not None and didv is not None:
            sets.append(self.cnn.scores(y, didv, gate))
        fits, log, refit = {}, [], set()
        ks = [self.k] + [w for w in self.widen]
        for k in ks:
            cands = self.names if k is None or k >= len(self.names) else shortlist(sets, k)
            for n in cands:
                if n not in fits:
                    fits[n] = fit(self.ops[n], y, gate, second_pass=False)
                    self.ops[n].clear()
            best = min(fits, key=lambda n: fits[n].per_column)
            if fits[best].per_column > self.bad_fit:                     # failed-fit flag: refit the best two
                for n in [n for n in sorted(fits, key=lambda n: fits[n].per_column) if n not in refit][:2]:
                    refit.add(n)
                    f2 = fit(self.ops[n], y, gate, second_pass=True)
                    self.ops[n].clear()
                    if f2.misfit < fits[n].misfit:
                        fits[n] = f2
                best = min(fits, key=lambda n: fits[n].per_column)
            log.append(dict(k=k if k else len(self.names), n_fitted=len(fits), best=best,
                            best_misfit=fits[best].per_column))
            if fits[best].per_column <= self.widen_above or len(fits) == len(self.names):
                break
        if self.rescue_k and fits[best].per_column > self.widen_above:
            fits, best = self.rescue(fits, y, gate, log)
        mis = {n: f.per_column for n, f in fits.items()}
        edge ={n: self._edge_penalty(n, fits[n].q, gate) for n in fits}
        if self.edge_prior:
            mis = {n: m + edge[n] / len(gate) for n, m in mis.items()}
        p = probabilities(mis, self.cal["tau"])
        ans = decide(p, self.index, self.A)
        bestn = min(mis, key=mis.get)
        ans.update(misfit=mis, edge_penalty=edge, n_cols=len(gate), fitted_params=to_params(fits[bestn].q), widening=log,
                   table_rank_of_best=sorted(sets[0], key=sets[0].get).index(bestn),
                   seconds=time.time() - t0)
        return ans
