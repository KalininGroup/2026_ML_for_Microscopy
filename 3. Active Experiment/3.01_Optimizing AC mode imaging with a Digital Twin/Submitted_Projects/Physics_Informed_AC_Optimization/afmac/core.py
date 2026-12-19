"""Shared machinery for the five AC-mode challenges.

* ``Instrument``: what a real operator knows after a tune - drive frequency, the free
  amplitude per drive volt, the amplitude InvOLS (metres per volt of setpoint), the spring
  constant.  It never changes Sample settings: the evaluator randomizes those.
* ``run_held``: one image scanned line by line (hold mode).  After every line a controller
  sees the line (instrument channels plus the twin's MaxForce/MinForce, which the challenge
  provides) and returns the settings of the next line.
* ``line_stats`` / ``image_score``: per-line and per-image numbers used by the controllers
  and by the benchmark.  Ground truth (Truth) is used only for scoring, never for control.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .client import SmartAFM, TwinError

CONTROL_CHANNELS = ["Height", "Amplitude", "Phase", "MaxForce", "MinForce"]
SCORE_CHANNELS = CONTROL_CHANNELS + ["Truth", "NormMean"]
DIRS = ("Trace", "Retrace")


# ================================================================ instrument
@dataclass
class Instrument:
    k: float                       # spring constant (N/m), the probe's nominal value
    f0: float
    q: float
    drive_freq: float
    m_per_drive_volt: float        # free amplitude per volt of drive at drive_freq
    amp_invols: float              # metres of amplitude per volt of setpoint_ac
    free_phase: float              # phase of the free oscillation at drive_freq
    A0_tune: float                 # free amplitude left by the auto-tune
    probe: str = ""
    seconds: float = 0.0

    def drive_for(self, A0: float) -> float:
        return float(np.clip(A0 / self.m_per_drive_volt, 0.001, 10.0))

    def setpoint_for(self, A0: float, r: float) -> float:
        return float(np.clip(r * A0 / self.amp_invols, 0.01, 10.0))

    def scan_for(self, A0: float, r: float) -> dict:
        return {"drive_amp": self.drive_for(A0), "setpoint_ac": self.setpoint_for(A0, r)}


def summary(twin: SmartAFM) -> dict:
    r = twin._call("GET", "/api/settings")
    return {"settings": r["settings"], "summary": r.get("summary", {}), "problems": r.get("problems", [])}


def prepare_ac(twin: SmartAFM, center_phase: bool = True, log=print) -> Instrument:
    """AC Mode, auto-tune, and (as on an Asylum instrument) put the free phase at 90 deg, so
    phase > 90 means net attractive and < 90 net repulsive interaction."""
    t0 = time.time()
    twin.put_settings(scan={"mode": "AC Mode", "phase_offset": 0.0})
    tune = twin.tune(auto=True)
    if center_phase:
        twin._call("POST", "/api/tune/center_phase", {})
    s = summary(twin)
    sc, sm, pp = s["settings"]["scan"], s["summary"], s["settings"]["params"]
    A0 = sm["free_amplitude"]
    inst = Instrument(k=pp["k"], f0=tune["f0"], q=tune["q"], drive_freq=sc["drive_freq"],
                      m_per_drive_volt=A0 / sc["drive_amp"],
                      amp_invols=A0 / sm["free_amplitude_volts"],
                      free_phase=90.0 if center_phase else float(np.interp(
                          sc["drive_freq"], tune["frequency"], tune["phase"])),
                      A0_tune=A0, probe=pp.get("probe", ""), seconds=time.time() - t0)
    log(f"tuned {inst.probe}: f0 {inst.f0/1e3:.1f} kHz Q {inst.q:.0f} k {inst.k} N/m, "
        f"A0 {A0*1e9:.1f} nm at {sc['drive_amp']*1e3:.0f} mV, phase offset {sc['phase_offset']:.1f}")
    return inst


# ================================================================== per line
def line_stats(d: dict, A_sp: float | None = None, A0: float | None = None) -> dict:
    """Numbers a controller uses, from one scanned line (trace + retrace)."""
    out = _line_stats(d, A_sp)
    x = d["data"]
    a = d.get("setpoint") or A_sp
    if "Amplitude" in x and a:
        es = [x["Amplitude"][k] - a for k in DIRS]
        e = np.concatenate(es)
        out["amp_err_abs"] = float(np.sqrt(np.nanmean(e ** 2)))
        lag = []
        for ee in es:
            ee = ee[np.isfinite(ee)]
            ee = ee - ee.mean() if ee.size else ee
            if ee.size > 8 and np.std(ee) > 0:
                lag.append(np.corrcoef(ee[:-1], ee[1:])[0, 1])
        out["lag1"] = float(np.mean(lag)) if lag else None
        if A0:
            # tip lost the surface: amplitude more than half-way back to free oscillation
            out["parachute"] = float(np.nanmean(e > 0.5 * (A0 - a)))
    if "Height" in x:
        h = np.concatenate([x["Height"][k] for k in DIRS])
        out["height_p2p"] = float(np.nanpercentile(h, 99) - np.nanpercentile(h, 1))
    return out


def _line_stats(d: dict, A_sp: float | None = None) -> dict:
    x = d["data"]
    cat = lambda ch: np.concatenate([x[ch][k] for k in DIRS if k in x[ch]])   # noqa: E731
    out = {"number": d["number"], "setpoint_m": d.get("setpoint")}
    if "MaxForce" in x:
        mf = cat("MaxForce")
        out.update(fmax=float(np.nanmax(mf)), f99=float(np.nanpercentile(mf, 99)),
                   fmed=float(np.nanmedian(mf)), touch=float(np.nanmean(mf > 0.05e-9)))
    if "MinForce" in x:
        out["fmin"] = float(np.nanmin(cat("MinForce")))
    if "Phase" in x:
        ph = cat("Phase")
        out.update(phase_med=float(np.nanmedian(ph)), phase_min=float(np.nanmin(ph)),
                   phase_max=float(np.nanmax(ph)), rep_frac=float(np.nanmean(ph < 90)),
                   att_frac=float(np.nanmean(ph > 90)))
    if "Amplitude" in x and (A_sp or d.get("setpoint")):
        a = A_sp or d["setpoint"]
        es = [x["Amplitude"][k] / a - 1 for k in DIRS]
        out["amp_err"] = float(np.sqrt(np.nanmean(np.concatenate(es) ** 2)))
        out["ringing"] = float(np.mean([np.nanstd(np.diff(e, 2)) / max(np.sqrt(np.nanmean(e ** 2)), 1e-12)
                                        for e in es]))
    if "Height" in x:
        tr, rt = x["Height"]["Trace"], x["Height"]["Retrace"]
        dd = (tr - np.nanmean(tr)) - (rt - np.nanmean(rt))
        out["tr_rt"] = float(np.sqrt(np.nanmean(dd ** 2)))
    out.update({f"twin_{k}": v for k, v in (d.get("metrics") or {}).items()})
    return out


# ===================================================================== runner
class Fixed:
    name = "fixed"

    def __init__(self, scan: dict | None = None):
        self.scan = scan or {}

    def start(self, scan: dict) -> dict:
        return {**scan, **self.scan}

    def update(self, line: dict) -> dict | None:
        return None

    def report(self) -> dict:
        return {}


def run_held(twin: SmartAFM, scan: dict, controller, channels=SCORE_CHANNELS, log=print,
             timeout: float = 3600) -> dict:
    """One held image; ``controller.start(scan)`` gives the first line's settings and
    ``controller.update(line)`` each next line's changes (or None, or {'stop': True})."""
    base = summary(twin)["settings"]["scan"]
    scan = controller.start({**base, **scan})
    t0 = time.time()
    rid = twin.start_image(scan, hold=True)
    lines, applied = [], dict(scan)
    try:
        for d in twin.lines(rid, channels=channels):
            d["applied"] = {k: applied.get(k) for k in ("setpoint_ac", "drive_amp", "gain", "scan_rate")}
            lines.append(d)
            if d["number"] >= scan["lines"] - 1 or time.time() - t0 > timeout:
                break
            change = controller.update(d) or {}
            if change.pop("stop", False):
                break
            applied.update(change)
            try:
                twin.next(rid, scan=change or None)
            except TwinError as e:
                if twin.state(rid).get("status") in ("queued", "running"):
                    raise
                log(f"  run {rid} ended early after line {d['number']}: {e}")
                break
    finally:
        if twin.state(rid).get("status") in ("queued", "running"):
            try:
                twin.stop(rid)
            except TwinError:
                pass
    try:
        twin.wait(rid, timeout=120)
    except TwinError:
        pass
    params = summary(twin)["settings"]["params"]
    return dict(run=rid, controller=getattr(controller, "name", "?"), scan=scan,
                seconds=time.time() - t0, lines=lines, params=params,
                twin_metrics=_safe(lambda: twin.metrics(rid)), **controller.report())


def _safe(f):
    try:
        return f()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


# ==================================================================== scoring
def tip_profile(u, radius: float, half_angle_deg: float, shape: str = "sphere"):
    """Height of the tip surface above its apex at lateral offset u."""
    u = np.abs(np.asarray(u, float))
    a = np.radians(half_angle_deg)
    if shape == "punch":
        return np.where(u <= radius, 0.0, (u - radius) / np.tan(a))
    ut = radius * np.cos(a)
    sphere = radius - np.sqrt(np.maximum(radius ** 2 - np.minimum(u, ut) ** 2, 0))
    return np.where(u <= ut, sphere, sphere + (u - ut) / np.tan(a))


def dilate(profile: np.ndarray, pixel: float, tip: np.ndarray) -> np.ndarray:
    """Grey-scale dilation along the line: I(x) = max_u s(x+u) - t(u); ``tip`` sampled at
    offsets -m..m pixels."""
    n, m = profile.size, (tip.size - 1) // 2
    best = np.full(n, -np.inf)
    for j, k in enumerate(range(-m, m + 1)):
        sh = np.full(n, -np.inf)
        if k >= 0:
            sh[:n - k] = profile[k:]
        else:
            sh[-k:] = profile[:n + k]
        best = np.maximum(best, sh - tip[j])
    return best


def tip_array(pixel: float, radius: float, half_angle: float, shape="sphere", reach=None):
    reach = reach or max(3 * radius, 4 * pixel)
    m = int(min(400, np.ceil(reach / pixel)))
    return tip_profile(np.arange(-m, m + 1) * pixel, radius, half_angle, shape)


def image_score(res: dict, force_limit: float | None = None) -> dict:
    """Image-level scores from the model-only channels (never seen by a controller).
    topo_err: Height - Truth, each line's median offset removed (drift);
    feedback_err: Height - (Truth dilated by the true tip), the part the feedback owns."""
    lines, p, sc = res["lines"], res["params"], res["scan"]
    pixel = sc["scan_size"] / sc["points"]
    tip = tip_array(pixel, p["tip_radius"], p["half_angle"], p.get("tip_shape", "sphere"))
    te, fe, mf, ph, trr = [], [], [], [], []
    for d in lines:
        x = d["data"]
        for k in DIRS:
            h, tr = x["Height"][k], x["Truth"][k]
            e = h - tr
            te.append(e - np.nanmedian(e))
            ideal = dilate(np.nan_to_num(tr), pixel, tip)
            f = h - ideal
            fe.append(f - np.nanmedian(f))
            mf.append(x["MaxForce"][k])
            ph.append(x["Phase"][k])
        a, b = x["Height"]["Trace"], x["Height"]["Retrace"]
        trr.append((a - np.nanmedian(a)) - (b - np.nanmedian(b)))
    te, fe, mf, ph, trr = (np.concatenate(v) for v in (te, fe, mf, ph, trr))
    truth_all = np.concatenate([d["data"]["Truth"]["Trace"] for d in lines])
    out = dict(lines=len(lines),
               topo_err_nm=1e9 * float(np.sqrt(np.nanmean(te ** 2))),
               feedback_err_nm=1e9 * float(np.sqrt(np.nanmean(fe ** 2))),
               feedback_p99_nm=1e9 * float(np.nanpercentile(np.abs(fe), 99)),
               trace_retrace_nm=1e9 * float(np.sqrt(np.nanmean(trr ** 2))),
               truth_rms_nm=1e9 * float(np.nanstd(truth_all)),
               fmax_nN=1e9 * float(np.nanmax(mf)), f99_nN=1e9 * float(np.nanpercentile(mf, 99)),
               fmed_nN=1e9 * float(np.nanmedian(mf)),
               touch_frac=float(np.nanmean(mf > 0.05e-9)),
               phase_att_frac=float(np.nanmean(ph > 90)), phase_rep_frac=float(np.nanmean(ph < 90)),
               scan_seconds=float(sum(1.0 / (d["applied"].get("scan_rate") or sc["scan_rate"]) for d in lines)),
               wall_seconds=res["seconds"])
    if force_limit is not None:
        out["force_ok"] = bool(out["fmax_nN"] <= force_limit * 1e9)
        out["over_limit_frac"] = float(np.nanmean(mf > force_limit))
    return out


# ======================================================================= io
def jsonable(x):
    if isinstance(x, np.ndarray):
        return [None if not np.isfinite(v) else float(v) for v in x.ravel()]
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if hasattr(x, "__dataclass_fields__"):
        return jsonable(asdict(x))
    return x


def save(res: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(res), f)
