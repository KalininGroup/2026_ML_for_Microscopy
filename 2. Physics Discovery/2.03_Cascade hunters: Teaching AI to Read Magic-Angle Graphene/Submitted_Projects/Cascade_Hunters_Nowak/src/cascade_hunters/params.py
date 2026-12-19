"""THF model parameters for any (theta, eps, w0/w1) inside the grid, written in the IPT_PARAMS format of tbg-ipt.

Source: the parameters stored with every grid cascade (taken from the tables of Calugaru et al., arXiv:2303.03429,
gate distance xi = 10 nm). Interactions scale exactly as 1/eps; theta and w0/w1 are interpolated linearly between
grid nodes (theta 1.00-1.10 in steps of 0.02; w0/w1 0.7, 0.8, 0.9). Outside the grid: get the tables from the paper.

    from cascade_hunters.params import thf_params, write_params
    write_params("params.json", theta=1.05, eps=5.5, w0w1=0.8)   # then: IPT_PARAMS=params.json python src/sweep.py ...
"""
import json
import numpy as np
from .io import theory_index, data_dir

INTERACTION_THF = ("U", "U2", "W1", "W3", "J", "KDH", "V", "WAV")   # all scale as 1/eps


def _node(theta, w0w1, eps):
    """Parameters of one grid node (theta, w0w1) rescaled to eps."""
    rows = [r for r in theory_index() if abs(r["theta"] - theta) < 1e-6 and abs(r["w0w1"] - w0w1) < 1e-6]
    if not rows:
        raise ValueError(f"no grid cascade at theta={theta}, w0w1={w0w1} (e.g. theta 1.10 with w0/w1 0.7 is unstable)")
    r = min(rows, key=lambda r: abs(r["eps"] - 6))
    P = json.loads(str(np.load(data_dir() / f"theory/ipt/{r['name']}.npz")["params_json"]))
    s = r["eps"] / eps
    thf = dict(P["thf"])
    for k in INTERACTION_THF:
        thf[k] = thf[k] * s
    return thf


def _bracket(x, nodes):
    nodes = sorted(nodes)
    if x < nodes[0] - 1e-9 or x > nodes[-1] + 1e-9:
        raise ValueError(f"{x} outside the grid {nodes[0]}..{nodes[-1]}")
    for a, b in zip(nodes[:-1], nodes[1:]):
        if a - 1e-9 <= x <= b + 1e-9:
            return [(a, (b - x) / (b - a)), (b, (x - a) / (b - a))]
    return [(nodes[0], 1.0)]


def thf_params(theta, eps, w0w1=0.8):
    """dict in the IPT_PARAMS format ({'thf': {...}, 'point': {...}, ...}) for the given point."""
    idx = theory_index()
    acc = {}
    for t, wt in _bracket(theta, {r["theta"] for r in idx}):
        for w, ww in _bracket(w0w1, {r["w0w1"] for r in idx}):
            if wt * ww == 0:
                continue
            for k, v in _node(t, w, eps).items():
                acc[k] = acc.get(k, 0.0) + wt * ww * v
    acc["THETA"] = theta
    return dict(source="cascade_hunters.params: grid parameters (Calugaru et al., arXiv:2303.03429, xi = 10 nm), "
                       "linear in theta and w0/w1, interactions scaled as 1/eps",
                point=dict(theta=theta, w0w1=w0w1, xi_nm=10, eps=eps), thf=acc)


def write_params(path, theta, eps, w0w1=0.8):
    P = thf_params(theta, eps, w0w1)
    with open(path, "w") as f:
        json.dump(P, f, indent=1)
    return P
