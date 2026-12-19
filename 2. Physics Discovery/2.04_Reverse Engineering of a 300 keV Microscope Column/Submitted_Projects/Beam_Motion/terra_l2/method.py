"""X3I L2 arm E, guarded condenser fit, frozen calibration and metrology."""
import json, time, traceback
from .design import prior_sigma
from .session import EmptyBeam
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
MIN_SECONDS_FOR_CURRENT = 900.0
PASS2_EDGE_MM = 4.9          # engine C3 z this far from the prior centre = at the +-2.5 sd fit bound
PASS2_SHIFT_SD = 5.0         # D' moves C3 z by more than this many engine sd
PASS2_PIN_SD_X = 10.0        # pinned prior sd = 10 x D' sd
C3_ROWS = ((8, "z_mm"), (9, "half_width_mm"), (10, "gain"))
CE_FILE, CE_SHA = "calC_E_devE16.json", '6bc211dabac85551ca34ca928b4d1bbdf46693f73932adee5fe4395cfa8a07db'
LOST = []
NOM = {}


def _relabel(est, ids):
    """Identifiability from sd / prior sigma with the organisers' thresholds (well < 0.1 <= coarse < 0.5 <= not)."""
    o = dict(ids)
    for n, p in est.items():
        if n == "c3_lens" or n not in NOM: continue
        for q, x in p.items():
            r = abs(x[1]) / prior_sigma(q, NOM[n]); o["%s.%s" % (n, q)] = "well" if r < 0.1 else ("coarse" if r < 0.5 else "not")
    return o


def _ce(est, log=print):
    try:
        return _ce_apply(est)
    except Exception:
        log("C_E calibration failed, D' rows kept:\n" + traceback.format_exc()); return est


def _relabel_safe(est, ids, log=print):
    try:
        return _relabel(est, ids)
    except Exception:
        log("identifiability relabel failed, D' labels kept:\n" + traceback.format_exc()); return ids


def _ce_apply(est):
    """C_E on a copy of D' estimates: non-C3 rows debiased (relative for half_width/gain) and sd x UCB factor."""
    import copy, hashlib
    f = HERE / "postfit" / CE_FILE; b = f.read_bytes()
    if hashlib.sha256(b).hexdigest() != CE_SHA: raise RuntimeError("C_E constants changed")
    C = json.loads(b); o = copy.deepcopy(est)
    for n, p in o.items():
        if n == "c3_lens": continue
        for q, x in p.items():
            k = "%s|%s" % (n, q); bias = C["rowcal"][k]
            x[0] = x[0] / (1 + bias) if q in ("half_width_mm", "gain") else x[0] - bias
            x[1] = abs(x[1]) * C["ucb"][k]
    return o


class Recovery:
    """Only an explicit server empty-ray error with unchanged charge allows the zero-coil read."""
    def __init__(self, dev): self._d = dev
    def __getattr__(self, n): return getattr(self._d, n)
    def acquire(self, exposure_s=0.01, binning=8):
        n0 = self._d.state()["acquisitions"]
        try:
            return self._d.acquire(exposure_s=exposure_s, binning=binning)
        except EmptyBeam as e:
            st = self._d.state()
            if st["acquisitions"] != n0: raise
            keep = {k: tuple(v) for k, v in st["deflector"].items()}
            for k in keep: self._d.set_deflector(k, 0.0, 0.0)
            shot = dict(self._d.acquire(exposure_s=exposure_s, binning=binning))
            for k, v in keep.items(): self._d.set_deflector(k, *v)
            shot["image"] = np.zeros_like(shot["image"]); LOST.append(n0 + 1)
            print("LOST-BEAM frame", n0 + 1, type(e).__name__, flush=True)
            return shot


class Offset:
    """Second pass on the same column: V3 starts from a fresh record (acquisitions == 0), so the count is shifted."""
    def __init__(self, dev): self._d = dev; self.off = dev.state()["acquisitions"]
    def __getattr__(self, n): return getattr(self._d, n)
    def state(self):
        st = dict(self._d.state()); st["acquisitions"] -= self.off; return st


def _c3_flag(eng, out):
    from .core import inversion
    ze, se = eng["estimates"]["c3_lens"]["z_mm"]; zd = out["estimates"]["c3_lens"]["z_mm"][0]
    edge = abs(ze - inversion.MU[8]) > PASS2_EDGE_MM
    shift = abs(zd - ze) > PASS2_SHIFT_SD * se
    return edge or shift, "engine z %.3f (prior %.1f), D' z %.3f, shift %.1f engine sd" % (ze, inversion.MU[8], zd, abs(zd - ze) / se)


def _pin_c3(pin):
    """Pin the C3 prior rows of V3's (already L2-patched) prior; V3 binds MU/SIG at import, so they are updated in place."""
    from .core import magnet, inversion
    from .core.protocol import PARAMS
    assert [PARAMS[j] for j, _ in C3_ROWS] == [("c3_lens", k) for _, k in C3_ROWS]
    base = magnet.prior
    def prior_pin():
        mu, sig, scale = base()
        for j, k in C3_ROWS: mu[j], sig[j] = pin[k]
        return mu, sig, scale
    mu0, sig0 = inversion.MU.copy(), inversion.SIG.copy()
    mu, sig, _ = prior_pin()
    magnet.prior = prior_pin; inversion.MU[:] = mu; inversion.SIG[:] = sig
    def undo():
        magnet.prior = base; inversion.MU[:] = mu0; inversion.SIG[:] = sig0
    return undo


def _pass2(col, l2, out, cj, workdir, partial, log):
    from .postfit import postfit_l2c3b
    from .core.guarded import solve as v3_solve
    pin = {k: [out["estimates"]["c3_lens"][k][0], PASS2_PIN_SD_X * out["estimates"]["c3_lens"][k][1]] for _, k in C3_ROWS}
    json.dump(pin, open(Path(workdir) / "pass2_pin.json", "w"), indent=1)
    t = time.time(); undo = _pin_c3(pin)
    try:
        est = v3_solve(Recovery(Offset(col)), str(Path(workdir) / "v3k_l2e_pass2"))
    finally:
        undo()
    keep = {n: {k: est["estimates"][n][k] for k in ks} for n, ks in l2.items()}
    ids = {"%s.%s" % (n, k): est["identifiability"].get("%s.%s" % (n, k)) for n, ks in l2.items() for k in ks}
    eng2 = dict(level="L2", estimates=keep, identifiability=ids, acquisitions=col.state()["acquisitions"], pin=pin)
    json.dump(eng2, open(Path(workdir) / "engine_l2e_pass2.json", "w"), indent=1)
    out2, info = postfit_l2c3b.postfit(eng2, cj)
    log("C3 second pass + D' in %.0f s: C3 z %.3f, data rms %.1e%s" % (time.time() - t, out2["estimates"]["c3_lens"]["z_mm"][0],
        info["data_rms"], " (guard fired: pass-2 engine rows kept)" if info["guard_fired"] else ""))
    if col.time_left() < 30.0:
        log("C3 second pass finished after the time limit: D' result kept"); return None
    e2 = _ce(out2["estimates"], log); i2 = _relabel_safe(e2, out2["identifiability"], log)
    partial(e2, i2, "pass2+d'+c")
    return e2, i2


def _estimate_core(col, level, workdir, partial, log=print):
    assert level == "L2"
    from .core import inversion
    if inversion.MU[3] != 0 or inversion.SIG[3] != 1.e-5:
        raise RuntimeError("L2 physics prior missing")
    LOST.clear()
    NOM.clear()
    from .core.guarded import solve as v3_solve
    st0 = col.state(); assert st0["level"] == "L2" and st0["acquisitions"] == 0, st0
    l2 = col.hidden_parameters()
    try:
        NOM.update(col.nominal())
    except Exception:
        pass
    t = time.time()
    est = v3_solve(Recovery(col), str(Path(workdir) / "v3k_l2e"))
    t_eng = time.time() - t
    keep = {n: {k: est["estimates"][n][k] for k in ks} for n, ks in l2.items()}
    ids = {"%s.%s" % (n, k): est["identifiability"].get("%s.%s" % (n, k)) for n, ks in l2.items() for k in ks}
    partial(keep, ids, "v3k-l2e")               # checkpoint before any further server call
    n1 = col.state()["acquisitions"]
    eng = dict(level="L2", estimates=keep, identifiability=ids, acquisitions=n1, lost_beam_frames=list(LOST))
    json.dump(eng, open(Path(workdir) / "engine_l2e.json", "w"), indent=1)
    log("V3K-L2 E done: %d images in %.0f s, lost-beam frames %s" % (n1, time.time() - t, LOST))
    if col.time_left() < MIN_SECONDS_FOR_CURRENT:
        log("time left %.0f s: stop after the engine" % col.time_left()); return keep, ids
    try:
        from .postfit import l3_current, postfit_l2c3b
        t = time.time(); des = l3_current.design(6)
        cur = l3_current.acquire_currents(col, des)
        cj = dict(level="L2", design=des, current_A=cur.tolist(), log_ratio=np.log(cur / 1e-9).tolist())
        json.dump(cj, open(Path(workdir) / "current_n6.json", "w"))
        out, info = postfit_l2c3b.postfit(eng, cj)
        log("D' post-fit: %d current reads + fit in %.0f s; data rms %.1e%s" % (len(des), time.time() - t, info["data_rms"],
            " (guard fired: engine rows kept)" if info["guard_fired"] else ""))
        partial(out["estimates"], out["identifiability"], "e+d'")
        ec = _ce(out["estimates"], log); ic = _relabel_safe(ec, out["identifiability"], log)
        partial(ec, ic, "e+d'+c")
    except Exception:
        log("current/post-fit failed, engine result kept:\n" + traceback.format_exc())
        return keep, ids
    try:
        flag, why = _c3_flag(eng, out)
        need = max(1500.0, 0.9 * t_eng + 300.0)     # practice: pass 2 took 0.76 x the first engine pass
        log("C3 second-pass check: %s -> %s; time left %.0f s (needs %.0f)" % (why, "FLAG" if flag else "no flag", col.time_left(), need))
        if flag and not info["guard_fired"] and col.time_left() > need:
            r = _pass2(col, l2, out, cj, workdir, partial, log)
            if r is not None: return r
    except Exception:
        log("C3 second pass failed, D'+C result kept:\n" + traceback.format_exc())
    return ec, ic


def estimate(col, level, workdir, partial, log=print):
    """Shipped L2 pipeline (E + D' + C_E, C3 pass 2), then the frozen projection-lens z post-step (post_steps.py)."""
    est, ident = _estimate_core(col, level, workdir, partial, log)
    try:
        from . import post_steps
        e2, i2, rep = post_steps.run(col, level, est, ident, partial, log)
        try: json.dump(rep, open(Path(workdir) / "post_report.json", "w"), indent=1)   # diagnostics only
        except Exception as e: log("post report not saved: %s" % e)
        return e2, i2
    except Exception:
        log("post-steps failed, core result kept:\n" + traceback.format_exc())
        return est, ident
