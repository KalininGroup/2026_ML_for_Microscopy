"""Final-frame (online) controllers for C4.  All start from the same initial settings (from
init.py) and change at most the integral gain and the setpoint ratio, between lines; the scan
rate is held (it is an experimental condition) unless a benchmark disturbance changes it.

  Fixed   never changes anything (matched fixed-gain reference); logs diagnosis only.
  B       deterministic supervisor: severe instability -> gain x0.7 at once; a weak warning
          must repeat on the next line (with growth) before gain x0.9; force above the budget
          on two lines -> r + 0.03 (setpoint logic independent of gain); tracking loss on two
          lines -> gain up (if below the verified gain) else r - 0.03; under-response after a
          disturbance -> gain back toward the tuned value; one settling line after each
          discretionary change; no gain change on noise-dominated lines.
  C       RLS-guided: log(err) = th0 + th1 log K + th2 log(slope/slope_ref), lambda 0.90 (chosen offline), seeded
          from the tuning ramp.  Each line: predict before update; candidate gains K x {0.9, 1, 1.1}
          within [0.5 K0, verified gain]; move only if the predicted error falls by more than
          the model's own uncertainty; a residual > 3 sigma (error much higher than predicted)
          -> gain x0.8 and model inflation.  Keeps only B's severe-instability cut.
  D       hybrid: B's supervisor first (severe, force, loss, confirmed warnings); then C's model
          proposals only when confident (>= 3 updates, small residuals, theta1 < -0.3 with
          margin); CUSUM on standardized residuals flags persistent condition changes (model
          inflated, reference renewed) without resetting on single features; a proposal that
          is followed by growth is reverted and model-guided increases are locked for the frame.

Every line's log entry holds the observations, the diagnosed states, the decision, the
proposed and applied gain, the reason, and (filled in on the next line) the response.
"""
from __future__ import annotations

import math
import time

import numpy as np

from afmac.c4x import features, states
from afmac.c4x.rls import CUSUM, RLS

NM, NN = 1e-9, 1e-9
KEYS = ("amp_err", "a_demand", "lag1", "lag2", "hf_frac", "ring", "fmax", "f99", "tr_rt", "relief",
        "tracking_loss_frac", "slope_p95", "noise_est", "amp_err_rel", "att_frac")


class Fixed:
    name = "fixed"

    def __init__(self, inst, A0, r, gain, rate, ref, gain_ok=None, cfg=None, r_max=0.9, **_):
        self.inst, self.A0, self.r, self.gain, self.rate = inst, A0, r, gain, rate
        self.K0, self.gain_ok = gain, gain_ok or gain
        self.ref = dict(ref or {})
        self.cfg = cfg or states.StateConfig()
        self.r_max = r_max
        self.log, self.settle, self.streak = [], 0, {}
        self.cpu = 0.0

    # interface used by core.run_held
    def settings(self):
        return {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}

    def physical(self):
        return dict(A0=self.A0, r=self.r, gain=self.gain, rate=self.rate)

    def start(self, scan):
        return {**scan, **self.settings()}

    def report(self):
        return {"control": self.log, "control_cpu_s": self.cpu}

    def _features(self, line):
        ap = line.get("applied") or {}
        gain = ap.get("gain") or self.gain
        A0 = self.A0 if ap.get("drive_amp") is None else ap["drive_amp"] * self.inst.m_per_drive_volt
        A_sp = (ap["setpoint_ac"] * self.inst.amp_invols) if ap.get("setpoint_ac") else self.r * self.A0
        f = features.line_features(line, A0=A0, A_sp=A_sp, gain=gain)
        f["gain_applied"] = gain
        return f

    def _bump(self, key, cond):
        self.streak[key] = self.streak.get(key, 0) + 1 if cond else 0
        return self.streak[key]

    def update(self, line):
        t0 = time.perf_counter()
        f = self._features(line)
        dg = states.diagnose(f, self.ref, self.cfg, gain=f["gain_applied"], gain_ok=self.K0)
        if self.log and self.log[-1].get("decision") not in (None, "hold"):
            self.log[-1]["response"] = {"growth": dg["evidence"].get("growth"), "amp_err": f.get("amp_err"),
                                        "fmax": f.get("fmax")}
        before = (self.gain, self.r)
        decision, reason, proposed = self.decide(f, dg)
        entry = {"number": line.get("number"), "obs": {k: f.get(k) for k in KEYS}, "states": dg["states"],
                 "evidence": dg["evidence"], "decision": decision, "reason": reason,
                 "gain_used": f["gain_applied"], "gain_proposed": proposed, "gain_next": self.gain,
                 "r_used": before[1], "r_next": self.r, "model": self.model_info(f)}
        self.log.append(entry)
        self.cpu += time.perf_counter() - t0
        return self.settings()

    def decide(self, f, dg):
        return "hold", "fixed controller", self.gain

    def model_info(self, f):
        m = getattr(self, "m", None) or getattr(getattr(self, "c", None), "m", None)
        if m is None:
            return None
        return {"theta": [float(x) for x in m.theta], "sigma": float(m.sigma), "pred": f.get("_pred"),
                "z": f.get("_z"), "P_trace": float(np.trace(m.P)), "count": m.count}


class B(Fixed):
    name = "B"

    def __init__(self, *a, cut_severe=0.7, cut_warn=0.9, r_step=0.03, **kw):
        super().__init__(*a, **kw)
        self.cut_severe, self.cut_warn, self.r_step = cut_severe, cut_warn, r_step
        self.ceiling = self.gain_ok

    def supervise(self, f, dg):
        st = set(dg["states"])
        g = dg["evidence"].get("growth")
        settling = self.settle > 0
        self.settle = max(0, self.settle - 1)
        if "OSC_SEVERE" in st:
            self.ceiling = min(self.ceiling, 0.9 * f["gain_applied"])
            self.gain = max(0.5, self.gain * self.cut_severe)
            self.settle = 1
            return "gain cut", f"severe instability (growth {g:.2f})", self.gain
        warn = self._bump("warn", "OSC_WARN" in st)
        force = self._bump("force", (f.get("f99") or 0) > self.cfg.f_budget)
        spikes = self._bump("spike", (f.get("fmax") or 0) > 3 * self.cfg.f_budget)
        loss = self._bump("loss", "TRACK_LOSS" in st)
        under = self._bump("under", "UNDER" in st)
        if warn >= 2 and not settling:
            self.ceiling = min(self.ceiling, f["gain_applied"])
            self.gain = max(0.5, self.gain * self.cut_warn)
            self.settle, self.streak["warn"] = 1, 0
            return "gain cut", "oscillation warning on two lines", self.gain
        if (force >= 2 or spikes >= 3) and self.r < self.r_max - 1e-9:
            self.r = min(self.r_max, self.r + self.r_step)
            self.streak["force"] = self.streak["spike"] = 0
            self.settle = 1
            return "r up", "force above the budget persists", self.gain
        if loss >= 2:
            self.streak["loss"] = 0
            self.settle = 1
            if self.gain < 0.95 * self.ceiling:
                self.gain = min(self.ceiling, self.gain * 1.15)
                return "gain up", "tracking loss (gain below verified)", self.gain
            if self.r > 0.3:
                self.r = max(0.3, self.r - self.r_step)
                return "r down", "tracking loss at the verified gain", self.gain
        if under >= 2 and not settling and self.gain < 0.95 * self.K0:
            self.gain = min(self.K0, self.gain * 1.25)
            self.streak["under"] = 0
            self.settle = 1
            return "gain up", "under-responsive, below the tuned gain", self.gain
        return None

    def decide(self, f, dg):
        out = self.supervise(f, dg)
        return out if out else ("hold", ",".join(dg["states"]), self.gain)


def _phi(f, slope_ref):
    K = f.get("gain_applied")
    s = f.get("slope_p95")
    if not K or not f.get("amp_err") or not s or not slope_ref:
        return None, None
    return np.array([1.0, math.log(K), math.log(max(s, 1e-15) / slope_ref)]), math.log(f["amp_err"])


class C(Fixed):
    """RLS-guided gain choice.  Seeded from the tuning lines at the chosen operating point."""
    name = "C"

    def __init__(self, *a, lam=0.90, seed_lines=(), **kw):
        super().__init__(*a, **kw)
        self.slope_ref = self.ref.get("slope_p95") or 1e-9
        th0 = [0.0, -1.0, 0.5]
        first = next((s for s in seed_lines if s.get("amp_err") and s.get("gain")), None)
        if first is not None:                   # prior: err = a / K through the first measured line
            th0[0] = math.log(first["amp_err"]) + math.log(first["gain"])
        self.m = RLS(3, lam=1.0, p0=1.0, theta0=th0)
        for s in seed_lines:
            s2 = dict(s, gain_applied=s.get("gain"))
            phi, y = _phi(s2, self.slope_ref)
            if phi is not None:
                self.m.update(phi, y)
        self.m.lam = lam
        self.m.inflate(2.0)
        self.locked = False

    def theta_ok(self):
        sd = math.sqrt(max(self.m.P[1, 1], 0.0)) * self.m.sigma
        return self.m.count >= 3 and self.m.theta[1] + 2 * sd < -0.3

    def model_step(self, f):
        phi, y = _phi(f, self.slope_ref)
        if phi is None:
            return None
        yp, sp = self.m.predict(phi)
        z = (y - yp) / max(sp, 1e-6)
        self.m.update(phi, y)
        f["_z"], f["_pred"] = z, yp
        return z

    def propose(self, f):
        K = self.gain
        lo, hi = 0.5 * self.K0, self.gain_ok
        best, bestv = K, None
        x = math.log(max(f.get("slope_p95") or self.slope_ref, 1e-15) / self.slope_ref)
        for c in (0.9 * K, K, 1.1 * K):
            if c < lo - 1e-9 or c > hi + 1e-9:
                continue
            yp, sp = self.m.predict([1.0, math.log(c), x])
            v = yp + (0.0 if c == K else 0.02)              # small cost of changing
            if bestv is None or v < bestv:
                best, bestv = c, v
        if best != K:
            ycur, scur = self.m.predict([1.0, math.log(K), x])
            if ycur - bestv < scur:                          # not better than the model's uncertainty
                return K
        return best

    def decide(self, f, dg):
        z = self.model_step(f)
        if "OSC_SEVERE" in dg["states"]:
            self.gain = max(0.5, self.gain * 0.7)
            self.m.inflate()
            return "gain cut", "severe instability", self.gain
        if z is not None and z > 3:
            self.gain = max(0.5, self.gain * 0.8)
            self.m.inflate()
            return "gain cut", f"error {z:.1f} sigma above the model", self.gain
        if self.settle:
            self.settle -= 1
            return "hold", "settling", self.gain
        if len(self.log) >= 3 and self.theta_ok():
            p = self.propose(f)
            if abs(p - self.gain) > 1e-9:
                self.gain = p
                self.settle = 1
                return ("gain up" if p > f["gain_applied"] else "gain down"), "model-guided", p
        return "hold", "model: no significant improvement", self.gain


class D(B):
    """Hybrid: B's supervisor has priority; C's model proposes only when confident."""
    name = "D"

    def __init__(self, *a, lam=0.90, seed_lines=(), cusum_h=4.0, **kw):
        super().__init__(*a, **kw)
        self.c = C(*a, lam=lam, seed_lines=seed_lines, **kw)
        self.cusum = CUSUM(k=0.5, h=cusum_h)
        self.recent, self.last_model_K, self.locked, self.changes = [], None, False, 0

    def decide(self, f, dg):
        self.c.gain = self.gain
        z = self.c.model_step(f)
        self.recent.append(f)
        self.recent = self.recent[-3:]
        if self.last_model_K is not None:                    # verify the model's last move
            g = dg["evidence"].get("growth") or 1.0
            if g >= 1.2 or set(dg["states"]) & {"OSC_WARN", "OSC_SEVERE"}:
                self.gain = self.last_model_K
                self.locked, self.last_model_K = True, None
                self.settle = 1
                return "gain revert", "growth after a model-guided change; model increases locked", self.gain
            self.last_model_K = None
        out = self.supervise(f, dg)
        if out:
            if out[0] == "gain cut":
                self.c.m.inflate()
            return out
        flag = self.cusum.update(z) if z is not None else 0
        if flag:
            self.changes += 1
            self.c.m.inflate()
            if len(self.recent) >= 2 and flag > 0 and not (set(dg["states"]) & {"OSC_WARN", "OSC_SEVERE"}):
                self.ref = {**self.ref, **{k: v for k, v in states.reference(self.recent[-2:]).items()
                                           if k in ("a_demand", "hf_frac", "lag1", "ring")}}
            return "hold", f"condition change detected (CUSUM {'+' if flag > 0 else '-'}); model re-learning", self.gain
        if self.settle or self.locked or len(self.log) < 3 or not self.c.theta_ok():
            return "hold", "deterministic hold", self.gain
        if self.c.m.sigma > 0.15:
            return "hold", "model unreliable (residual scale)", self.gain
        p = self.c.propose(f)
        p = min(p, self.ceiling)
        if abs(p - self.gain) > 1e-9:
            self.last_model_K = self.gain
            self.gain = p
            self.settle = 1
            return ("gain up" if p > f["gain_applied"] else "gain down"), "model-guided (confident)", p
        return "hold", "no significant model improvement", self.gain


class D2(D):
    """D with model-guided increases capped at the tuned gain K0 (the tuning's 0.85 safety
    margin below the highest verified gain is kept). Added 17 Dec after the dynamic test, where
    D started at 0.3 K0 climbed in +10 % model steps to 1.13 K0 and produced a 13.5 nN spike.
    Everything else is D unchanged."""
    name = "D2"

    def decide(self, f, dg):
        cap = getattr(self, "K0", None)
        if cap is not None:
            self.ceiling, saved = min(self.ceiling, cap), self.ceiling
        out = super().decide(f, dg)
        if cap is not None and self.ceiling == cap:
            self.ceiling = min(saved, self.ceiling) if out[0] == "gain cut" else saved
        return out


CONTROLLERS = {"fixed": Fixed, "B": B, "C": C, "D": D, "D2": D2}


class Disturb:
    """Benchmark-only wrapper (never part of a submitted controller): from line ``at`` on, the
    scan rate is multiplied by ``rate_factor`` (a change in the required scan conditions)."""

    def __init__(self, inner, at=12, rate_factor=2.0):
        self.inner, self.at, self.k = inner, at, rate_factor
        self.name = f"{inner.name}+rate_x{rate_factor}@{at}"
        self.n = 0

    def start(self, scan):
        return self.inner.start(scan)

    def update(self, line):
        out = dict(self.inner.update(line))
        self.n = (line.get("number") or 0) + 1
        if self.n >= self.at:
            out["scan_rate"] = self.inner.rate * self.k
        return out

    def report(self):
        return {**self.inner.report(), "disturbance": {"line": self.at, "rate_factor": self.k}}
