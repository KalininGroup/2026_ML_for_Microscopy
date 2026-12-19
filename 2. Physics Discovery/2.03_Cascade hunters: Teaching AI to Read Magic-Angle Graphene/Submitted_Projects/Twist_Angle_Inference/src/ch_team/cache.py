"""Fit cache: pay the 4.4 s axis fit once per (item, fit-code) pair.

Fitting is slow; applying a fit is milliseconds. Separating them is what makes the full
subset-lattice ablation (fitted x oracle x which corrections) cheap enough to be the default
rather than a day-later forensic exercise - see D-025, D-026.

The key includes a hash of the fitting code, so editing `nuisance.py` invalidates the cache
automatically. Scoring stale fits against new code is the obvious way to get an "impossible"
result; when a result looks impossible, check the key before theorising.
"""
import hashlib, json, os
from pathlib import Path

import numpy as np

from .interfaces import AxisFit

CACHE_DIR = Path(os.environ.get("CH_FIT_CACHE", Path.home() / ".cache" / "ch_team" / "fits"))
_SOURCES = ("nuisance.py", "interfaces.py")


def item_hash(pe) -> str:
    """Content hash of one pseudo-experiment. Independent of how it was produced."""
    h = hashlib.sha256()
    for k in ("bias", "gate", "didv"):
        a = np.ascontiguousarray(np.asarray(pe[k], dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:24]


def source_hash() -> str:
    """Hash of the fitting code, so a code edit invalidates every cached fit."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in _SOURCES:
        h.update((here / name).read_bytes())
    return h.hexdigest()[:12]


def _path(ih, sh):
    return CACHE_DIR / sh / f"{ih}.json"


def load(pe, sh=None):
    p = _path(item_hash(pe), sh or source_hash())
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return AxisFit(**{k: d[k] for k in ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip")},
                   sigma=d.get("sigma"))


def store(pe, axes, sh=None):
    p = _path(item_hash(pe), sh or source_hash())
    p.parent.mkdir(parents=True, exist_ok=True)
    sig = axes.sigma or {}
    sig = {k: v for k, v in sig.items() if k != "posterior"}      # posterior is large and re-derivable
    p.write_text(json.dumps(dict(v_cnp=axes.v_cnp, dv_per_nu=axes.dv_per_nu, c_nl=axes.c_nl,
                                 de0=axes.de0, gamma_tip=axes.gamma_tip, sigma=sig)))
    return p


def fit_cached(pe, matcher=None, refresh=False):
    """`nuisance.fit_axes(pe)` with the result cached on disk."""
    from .nuisance import fit_axes
    sh = source_hash()
    if not refresh:
        hit = load(pe, sh)
        if hit is not None:
            return hit
    axes = fit_axes(pe, matcher=matcher)
    store(pe, axes, sh)
    return axes


def _worker(args):
    pe, refresh = args
    from cascade_hunters.baseline import Baseline
    global _B
    try:
        _B
    except NameError:
        _B = Baseline()
    return fit_cached(pe, matcher=_B, refresh=refresh)


def fit_many(items, workers=None, refresh=False):
    """Fit a list of Labelled items (or raw pe dicts) in parallel, caching each.

    Cache hits are returned without starting a pool, so a repeated study costs seconds.
    """
    pes = [getattr(it, "pe", it) for it in items]
    sh = source_hash()
    out = [None if refresh else load(pe, sh) for pe in pes]
    todo = [i for i, o in enumerate(out) if o is None]
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        n = workers or max(1, (os.cpu_count() or 2) - 1)
        with ProcessPoolExecutor(max_workers=n) as ex:
            for i, axes in zip(todo, ex.map(_worker, [(pes[i], refresh) for i in todo], chunksize=1)):
                out[i] = axes
    return out
