"""Candidate proposers: cut 86 cascades to a short list for the exact fit.

Two independent proposers, so that one failure mode does not drop the true cascade:
  * TableProposer (physics): for every cascade, the gate-map table search alone (gatemap.py) with nominal values
    of the other instrument parameters, from two broadening starts. Robust to miscalibration by construction.
  * CNNProposer (learned, optional, needs torch and a trained model, see cnn.py).
The starter-kit correlation (baseline.py) is available as a third, weak proposer.

`shortlist` takes the union of each proposer's top k; the pipeline widens k (10 -> 20 -> 40 -> all) when the best
exact fit is still bad.
"""
import numpy as np
from . import gatemap
from .nuisance import STARTS

PROPOSAL_GRID = dict(V_cnp=np.arange(-2.0, 2.0001, 0.1), lever=np.arange(-9.0, 9.0001, 0.5) / 100,
                     c_nl=np.arange(-0.16, 0.16001, 0.02))


class TableProposer:
    def __init__(self, ops):
        self.ops = ops                                    # dict name -> render.Operator

    def scores(self, y, gate):
        """dict name -> best table misfit per column (lower is better)."""
        out = {}
        for name, op in self.ops.items():
            best = np.inf
            for q0 in STARTS.values():
                c = gatemap.table_search(op, y, gate, q0, grid=PROPOSAL_GRID, keep=1)
                best = min(best, c[0][0])
            out[name] = best / len(gate)
        return out


class CorrelationProposer:
    """Starter-kit baseline (didv correlation at the nominal calibration); higher is better -> negated."""
    def __init__(self):
        from ..baseline import Baseline
        self.b = Baseline()

    def scores(self, didv, gate):
        return {k: -v for k, v in self.b.scores(didv, gate).items()}


class CNNProposer:
    def __init__(self, path, names):
        from .cnn import load_model
        self.model, self.classes = load_model(path)
        missing = set(names) - set(self.classes)
        if missing:
            raise ValueError(f"model {path} does not know cascades {sorted(missing)[:3]}...")

    def scores(self, current, didv, gate):
        from .cnn import predict_logp
        lp = predict_logp(self.model, current, didv, gate)
        return {c: -float(v) for c, v in zip(self.classes, lp)}


def top(scores, k):
    return [n for n, _ in sorted(scores.items(), key=lambda t: t[1])[:k]]


def shortlist(score_sets, k):
    """Union of the top k of every proposer (dicts name -> score, lower is better), order of first appearance."""
    out = []
    for i in range(k):
        for s in score_sets:
            t = top(s, k)
            if i < len(t) and t[i] not in out:
                out.append(t[i])
    return out
