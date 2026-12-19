"""Kohen's "trained search for 4 images, then climb" (koandgo/full-workspace 774f591, workspace/local/ms_search.py,
ms_finish.py, ms_round2.py; frozen settings in outputs/model_search/PLAN.md, scored as in ms_final_score.py), for the playground.

Kohen's code is imported unedited from vendor/koandgo_full-workspace. What this file adds:
  * path handling: his modules read files relative to his workspace folder, so their numpy is wrapped to resolve those paths;
  * one start at a time (his runs batched 4 starts, which share a random-number stream: about 1 in 9 searches differ
    from his saved runs in some request, on the same GPU code);
  * the climb replayed through a recording copy of his Scope, so the page can show every image;
  * the team's simulated-edge rule: settings up to 2 steps outside the grid give the simulated frame's values (his
    tables and score maps already hold them), further out the run ends as "left the area". His own rule is recorded
    images only (refused, costs an image), kept as the *_ro methods.

Settings exactly as his finalists: signals "mix" (3 brightness-free mixes for kind "out", 3 mixes of all 137 features plus
gradient energy for kind "in"), temper 1, ridge 0.3, 6 search requests saved, the climb takes over at 50% certainty or after
4 requests, climb score lmin1.5/mean2+hmin2/mean2 (out) or lmin1.5+hmin2 (in), 25 images at most. Training: every sample
recorded on another day than the one scored (his "days" split), so the scored sample and its day are always held out.
"""
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as _np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "vendor" / "koandgo_full-workspace" / "workspace"
MARGIN = 2
SCORE = {"out": "lmin1.5/mean2+hmin2/mean2", "in": "lmin1.5+hmin2"}
LOCK = threading.Lock()


class _Np:
    """numpy, with np.load reading paths relative to Kohen's workspace folder."""
    def __getattr__(self, k):
        return getattr(_np, k)

    @staticmethod
    def load(f, *a, **k):
        f = Path(f)
        return _np.load(f if f.is_absolute() else ROOT / f, *a, **k)


@lru_cache(maxsize=1)
def mods():
    """(ms_search, ms_signals, ms_finish, ms_round2, ms_scores). ms_search makes an output folder on import: done in ROOT."""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise RuntimeError("This search needs PyTorch, which is optional. Install it with: pip install torch") from None
    sys.path[:0] = [str(ROOT), str(ROOT / "local")]
    here = os.getcwd()
    os.chdir(ROOT)
    try:
        import ms_search, ms_signals, ms_finish, ms_round2, ms_scores
    finally:
        os.chdir(here)
    for m in (ms_search, ms_signals, ms_finish, ms_round2, ms_scores):
        m.np = _Np()
    return ms_search, ms_signals, ms_finish, ms_round2, ms_scores


def params(kind):
    m = mods()[0]
    return {**m.DEF, "images": 6, "temper": 1.0, "ridge": 0.3, "kind": kind}


@lru_cache(maxsize=None)
def model(day, kind):
    m, S, *_ = mods()
    import torch
    p = params(kind)
    train = m.training(day, p)
    assert train and all(S.DAY[u] != day for u in train)
    M = m.build(train, p)
    M["tl"], M["ts"] = (torch.tensor(M.pop(k).astype(_np.float16), device=m.DEV) for k in ("lib", "sd"))
    return M, train


# ---- the same measurements with the 2-step margin of simulated frames kept (his own functions strip it)
@lru_cache(maxsize=None)
def phi_margin(v, kind):
    m, S, *_ = mods()
    z = _Np.load(f"local/sem-afas-review/tables/{v}.npz")
    off, F, h = z["off"].astype(int), z["F"].astype(_np.float64), z["half"].astype(int)
    out = _np.full((*(2 * h + 1 + 2 * MARGIN), F.shape[1]), _np.nan)
    out[tuple((off + h + MARGIN).T)] = F
    if kind == "out":
        return out[..., S.STRICT]
    with _Np.load(f"outputs/baselines/bank/{v}.npz") as b:
        g = _np.log(_np.maximum(b["lmin2"].astype(float), 1e-12))
    return _np.concatenate([out, g[..., None]], -1)


@lru_cache(maxsize=None)
def score_margin(v, name):
    """ms_scores.field(v, name), margin kept."""
    with _Np.load(f"outputs/baselines/bank/{v}.npz") as z:
        b = {k: _np.log(_np.maximum(z[k].astype(float), 1e-12)) for k in z.files if k != "tiles"}
    f = phi_margin(v, "in")
    b["mean"] = _np.log(f[..., 134] * 255)
    out = 0
    for t in name.split("+"):
        a, _, d = t.partition("/")
        out = out + (b[a] - {"": 0, "mean2": 2 * b["mean"]}[d])
    return out


class Left(Exception):
    pass


class Scope:
    """His ms_finish.Scope, recording every image. sim: the margin of simulated frames is open, beyond it the run ends."""
    def __init__(self, v, kind, sim, limit=25):
        _, _, F, R2, _ = mods()
        self.sim, self.limit, self.seen, self.n, self.at, self.order = sim, limit, {}, 0, None, []
        self.f = score_margin(v, SCORE[kind]) if sim else R2.field(v, SCORE[kind])
        self.shape = tuple(n - 2 * MARGIN for n in self.f.shape) if sim else self.f.shape

    def value(self, p):
        if all(0 <= a < b for a, b in zip(p, self.shape)):
            return float(self.f[tuple(a + MARGIN * self.sim for a in p)])
        if self.sim:
            if all(-MARGIN <= a < b + MARGIN for a, b in zip(p, self.shape)):
                return float(self.f[tuple(a + MARGIN for a in p)])
            raise Left(p)
        return None

    def look(self, p):
        p = tuple(int(a) for a in p)
        self.n += 1
        self.at = p
        self.order.append(p)
        self.seen[p] = self.value(p)
        return self.seen[p]

    def top(self):
        return max((p for p in self.seen if self.seen[p] is not None), key=lambda p: self.seen[p])


def run(v, start, kind="in", sim=True):
    """Returns (settings in order with a note each, final setting, outcome). Settings are grid indices (z, x, y)."""
    m, S, F, R2, _ = mods()
    with LOCK:
        M, _ = model(S.DAY[v], kind)
        fld = phi_margin(v, kind) @ M["sig"].w
        shape = tuple(n - 2 * MARGIN for n in fld.shape[:3])
        left = []

        def ask(i, a):
            if all(0 <= q < h for q, h in zip(a, shape)):
                return fld[tuple(q + MARGIN for q in a)]
            if sim and all(-MARGIN <= q < h + MARGIN for q, h in zip(a, shape)):
                return fld[tuple(q + MARGIN for q in a)]
            if sim:
                left.append(a)
            return None

        seed = int(v[4:]) * 1_000_000 + start[0] * 10_000 + start[1] * 100 + start[2]
        q = m.batch(M, ask, [tuple(start)], seed, params(kind))[0]
    tau, cap = 0.5, 4
    n = min(cap, len(q["asked"]))
    i = next((i for i in range(n) if q["imaged"][i] and q["certainty"][i] >= tau), n - 1)
    notes = [f"Trained search: most likely optimum at this request {100 * c:.0f}% certain" for c in q["certainty"]]
    sc = Scope(v, kind, sim)
    out = []
    try:
        for j, p in enumerate(q["asked"][:i + 1]):
            if sim and tuple(p) in map(tuple, left):
                raise Left(p)
            sc.look(tuple(p))
            out.append((tuple(p), "start" if j == 0 else "probe", "" if j == 0 else notes[j - 1]))
        k = len(sc.order)
        cur = F.climb(sc, tuple(q["favourite"][i]))
        for p in sc.order[k:]:
            out.append((p, "check", "Climb: neighbour of the best image so far"))
    except Left as e:
        p = tuple(int(x) for x in e.args[0])
        out.append((p, "check", "More than 2 steps outside the recorded settings: run ended"))
        return out, p, "left the area"
    return out, cur, "stopped"
