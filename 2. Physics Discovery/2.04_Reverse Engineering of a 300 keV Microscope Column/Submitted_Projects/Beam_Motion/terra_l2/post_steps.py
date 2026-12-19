"""Restricted to the three frozen X3I L2 stages and their original timing gates."""
from pathlib import Path
from importlib import import_module
import copy, math, time, hashlib, collections
import numpy as np
from .design import prior_sigma
POST_SHA = {'pz_post_l2r': 'e30d5875c0072012e74be5f15e861fd110ff5e4f78a38fb1b3083453a426fa48', 'defz_post_l2': 'f3f12ba44640a73339572c474130a8cf24831579341868b4ec41da47fdba9764', 'iso_post_l2': '81fec6a6418e834bcbacba816bcfbb3ec995621f81188b2a8b6a5486e092486c'}
CHAIN = {"L2": (('pz_post_l2r', 700.0), ('defz_post_l2', 400.0), ('iso_post_l2', 300.0))}
PZ_ROWS = ("projector_lens_1", "projector_lens_2", "intermediate_lens", "diffraction_lens")
PZ_FLOOR_MM = 1e-3
ON = True


class PostCol:
    """Pass-through over the budgeted column: adds .level, copies each image to a writable array, counts reads."""
    def __init__(self, col, level):
        self.__dict__.update(_c=col, level=level, n=0)

    def acquire(self, exposure_s=0.01, binning=8):
        s = self._c.acquire(exposure_s=exposure_s, binning=binning)
        self.__dict__["n"] = self.n + 1
        if isinstance(s, dict):
            if isinstance(s.get("image"), np.ndarray) and not s["image"].flags.writeable:
                s["image"] = np.array(s["image"])
            if "cost" not in s:                      # older oracle builds do not report the budget cost
                s["cost"] = max(1, int(math.floor(float(exposure_s) / 5.0 + 1e-9))) / math.sqrt(int(binning))
        return s

    def state(self):                                 # only pz_post_l2 reads state(), for "level"
        st = dict(self._c.state())
        for k in ("seed", "acquisitions", "budget_used"): st.pop(k, None)
        return st

    def __getattr__(self, k):
        return getattr(self.__dict__["_c"], k)


def _invalid(ref, est):
    """'' if a module's rows have exactly the keys of the rows it was given and each is a finite [value, sd], sd > 0."""
    try:
        if set(est) != set(ref) or any(set(est[n]) != set(ref[n]) for n in ref): return "row keys changed"
        bad = ["%s.%s" % (n, k) for n, ps in est.items() for k, x in ps.items()
               if not (len(x) == 2 and all(math.isfinite(float(v)) for v in x) and float(x[1]) > 0)]
        return "invalid rows %s" % bad[:5] if bad else ""
    except Exception as e:
        return "malformed rows (%s: %s)" % (type(e).__name__, e)


def _labels(ids, old, new, nom):
    """Identifiability of the rows a module changed, by the rule of every stage before it (V3 pipeline.report,
    postfit_l3.classify, claude_l2._relabel): sd / prior sigma < 0.1 well, < 0.5 coarse, else not."""
    o = dict(ids)
    for n, k in changed_rows(old, new):
        r = abs(float(new[n][k][1])) / prior_sigma(k, nom.get(n, {}))
        o["%s.%s" % (n, k)] = "well" if r < 0.1 else ("coarse" if r < 0.5 else "not")
    return o


def _logger(lines):
    """A module's log: the last lines (each cut to 300 characters) go to post_report.json only; it never raises."""
    def mlog(*a, **k):
        try: lines.append(" ".join(map(str, a))[:300])
        except Exception: pass
    return mlog


def _load(name):
    digest = POST_SHA[name]
    path = Path(__file__).parent / "post" / (name + ".py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("post-stage integrity error: " + name)
    return import_module(".post." + name, package=__package__)


def run(col, level, est, ident, partial=None, log=print):
    """Return (est, ident, report). est/ident are the core result; rows a module measured replace the core rows."""
    rep = {}
    if not ON or level not in CHAIN: return est, ident, rep
    pc = PostCol(col, level)
    cur = dict(level=level, estimates=copy.deepcopy(est), identifiability=copy.deepcopy(ident))
    nom, ran = [], False                             # public design (labels only, fetched once), any module entered
    for name, need in CHAIN[level]:
        left = col.time_left()
        if left < need:
            rep[name] = dict(skipped="time left %.0f s < %.0f s" % (left, need)); log("post %s skipped: %s" % (name, rep[name]["skipped"])); continue
        t0, n0, ran = time.time(), pc.n, True
        lines = collections.deque(maxlen=200)        # the module's own log, for post_report.json only
        try:
            col.reset()
            m = _load(name)
            new, info = m.post_step(pc, copy.deepcopy(cur), log=_logger(lines))
            g = bool(info.get("guard_fired")) if isinstance(info, dict) else True
            reason = info.get("reason") if isinstance(info, dict) else None
            if not g:
                if name.startswith("pz_post"):
                    for el in PZ_ROWS:
                        v, s = new["estimates"][el]["z_mm"]; new["estimates"][el]["z_mm"] = [v, max(abs(float(s)), PZ_FLOOR_MM)]
                bad = _invalid(cur["estimates"], new["estimates"])
                if bad: g, reason = True, "wrapper: " + bad    # treated as a guard: the previous rows stay
            if not g:
                ids = new.get("identifiability", cur["identifiability"])
                try:
                    if not nom: nom.append(col.nominal())
                    ids = _labels(ids, cur["estimates"], new["estimates"], nom[0])
                except Exception as e:
                    log("post %s: labels not recomputed: %s" % (name, e))
                nxt = dict(level=level, estimates=new["estimates"], identifiability=ids)
                if partial is not None and partial(nxt["estimates"], nxt["identifiability"], "post:" + name) is False:
                    raise RuntimeError("checkpoint rejected")
                cur = nxt                            # committed only once its checkpoint is written
            rep[name] = dict(guard=g, reads=pc.n - n0, s=round(time.time() - t0, 1), reason=reason)
        except Exception as e:
            rep[name] = dict(guard=True, reads=pc.n - n0, s=round(time.time() - t0, 1), error="%s: %s" % (type(e).__name__, e))
            try: col.set_ht_offset(0.0); col.reset()
            except Exception: pass
        log("post %s: %s" % (name, rep[name]))
        rep[name]["log"] = list(lines)
    if ran:                                          # leave the column at its reset state after the last module
        try: col.reset()
        except Exception as e: log("post: final reset failed: %s" % e)
    return cur["estimates"], cur["identifiability"], rep


def changed_rows(est0, est1):
    """(element, param) pairs whose value or sd a post-step changed."""
    out = []
    for el, ps in est1.items():
        for k, v in ps.items():
            if est0.get(el, {}).get(k) != v: out.append((el, k))
    return out
