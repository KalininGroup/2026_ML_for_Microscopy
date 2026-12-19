"""Secondary studies: sensor placement, heating-rate x hold sweep, repeat-cycle reproducibility,
literature anchors."""
from __future__ import annotations

import itertools

import numpy as np

from . import correct as C
from .evaluate import FRAME, PX_NM, _at_line, lateral_rms
from .instrument import load_config, perturb_config, simulate
from .observe import observe
from .programme import Programme
from .twin import identify

CANDIDATES = ["S", "B1", "B2", "B3", "G1", "G2"]
KF_FIXED = dict(sensor_sigma=0.5, q_T=3e-3, q_v=(1e-3, 1e-3, 1e-3), use_f0=False)


def placement_one(args):
    """One instrument x one sensor set: identify the twin on A, test on B and E (real-time)."""
    inst, extra = args
    cfg = load_config() if inst < 0 else perturb_config(load_config(), inst)
    sensors = ("H",) + tuple(extra)
    runA = simulate(Programme.load("A_calibration"), cfg, seed=11 + max(inst, 0))
    oc = observe(runA, sensors=sensors, fix_every_s=32, seed=11)
    tw = identify(oc)
    sr = C.SensorRegression().fit(oc)
    out = []
    for name in ["B_fast_short", "E_staircase"]:
        run = simulate(Programme.load(name), cfg, seed=200 + max(inst, 0))
        obs = observe(run, sensors=sensors, fix_every_s=FRAME, seed=200)
        d = _at_line(run)
        r = dict(instrument=inst, sensors="+".join(extra) if extra else "(heater only)", n_extra=len(extra),
                 programme=name)
        r["twin"] = lateral_rms(d - C.kalman(obs, tw, **KF_FIXED))
        r["twin_f0"] = lateral_rms(d - C.kalman(obs, tw, **{**KF_FIXED, "use_f0": True}))
        r["sensreg"] = lateral_rms(d - C.with_ztrack(sr.forecast(obs), obs))
        out.append(r)
    return out


def placement_jobs(instruments=(-1, 1, 2, 3)):
    sets = [()] + [c for n in (1, 2, 3) for c in itertools.combinations(CANDIDATES, n)]
    return [(i, s) for i in instruments for s in sets]


def frame_warps(d, start, end=None):
    """Shape distortion (nm, mean-centred) of uncorrected frames started every minute from `start`,
    keeping only frames that end by `end` (default: end of the run)."""
    out = []
    N = d.shape[1] if end is None else int(end) + 1
    for t0 in range(int(start), N - FRAME, 60):
        e = d[:2, t0:t0 + FRAME]
        out.append((t0, float(np.max(np.hypot(*(e - e.mean(1, keepdims=True)))))))
    return out


def sweep_one(args):
    rate, hold = args
    prog = Programme.simple(setpoint_C=60.0, rate_C_per_min=rate, hold_min=hold, post_min=60.0)
    run = simulate(prog, load_config(), seed=5)
    kt, _, labels = prog.knots()
    hs, he = kt[labels.index("hold")], kt[labels.index("hold") + 1]
    d = run.d
    # lateral speed over 60 s windows (nm/min); single-sample stick-slip jumps would dominate a derivative
    v = np.r_[np.zeros(60), np.hypot(*(d[:2, 60:] - d[:2, :-60]))]
    k_hs, k_he = int(hs), int(he)
    warps = frame_warps(d, hs, he)          # whole frame must fit inside the hold at the setpoint
    first_good = next(((t0 - hs) / 60 for t0, w in warps if w < PX_NM), np.nan)   # NaN = no qualifying frame
    # distortion of a frame started the moment the setpoint is reached
    e = d[:2, k_hs:k_hs + FRAME]
    w0 = float(np.max(np.hypot(*(e - e.mean(1, keepdims=True)))))
    # frame started 2 min before the end of the hold (hold-duration effect on the cooling transient)
    post = d[:2, k_he:k_he + FRAME]
    return dict(rate=rate, hold=hold, peak_speed=float(v[:k_he].max()), speed_end_hold=float(v[k_he - 30:k_he].mean()),
                lateral_at_end_hold=float(np.hypot(*d[:2, k_he])), z_range=float(np.ptp(d[2])),
                warp_at_setpoint=w0, first_good_frame_min=first_good,
                residual_after_cycle=float(np.hypot(*d[:2, -1])), z_after_cycle=float(d[2, -1]),
                hold_minutes_good=float(sum(1 for t0, w in warps if w < PX_NM)),
                sample_T_end_hold=float(run.node("S")[k_he - 1]), heater_T_end_hold=float(run.node("H")[k_he - 1]))


def repeat_cycles(seeds=(5, 6, 7)):
    """Three identical cycles: is the drift direction and time course reproducible, and does the twin
    (identified on programme A only, driven open loop by the heater reading) reproduce it?"""
    cfg = load_config()
    runA = simulate(Programme.load("A_calibration"), cfg, seed=1)
    tw = identify(observe(runA, fix_every_s=32, seed=1))
    prog = Programme.load("D_repeat_cycles")
    kt, _, labels = prog.knots()
    starts = [kt[i] for i, l in enumerate(labels) if l == "heat"]
    L = int(starts[1] - starts[0])
    res = []
    for s in seeds:
        run = simulate(prog, cfg, seed=s)
        dH = run.sensors["H"] - run.sensors["H"][0]
        pred = tw.drift(tw.simulate(dH), dH)
        cyc = [run.d[:, int(a):int(a) + L] - run.d[:, [int(a)]] for a in starts]
        pcyc = [pred[:, int(a):int(a) + L] - pred[:, [int(a)]] for a in starts]
        res.append(dict(seed=s, t=np.arange(L), cycles=cyc, pred=pcyc))
    return res, starts


def anchors():
    """Model values next to the literature anchors used to set the virtual instrument's scale."""
    cfg = load_config()
    out = []
    # (1) fast ramp 30 -> 70 C in 40 s (Checa Nualart et al. 2023, Cypher, Fig. 2a): ~2 um in 40 s, untracked.
    # Time-matched: displacement measured from ramp onset at 10/20/30/40 s; 340 s shown separately.
    p = Programme(name="checa", T_start_C=30.0, pre_hold_min=2,
                  steps=[{"ramp_to_C": 70, "rate_C_per_min": 60}, {"hold_min": 10}])
    r = simulate(p, cfg, seed=3)
    k0 = int(p.knots()[0][1])
    lat = lambda k: np.hypot(*(r.d[:2, k] - r.d[:2, k0])) / 1000
    out.append(dict(anchor="Lateral motion 40 s after the start of a 30->70 C ramp lasting 40 s",
                    literature="~2 um over 40 s (Checa Nualart et al. 2023, Cypher heater, untracked)",
                    model=f"{lat(k0 + 40):.2f} um at 40 s ({lat(k0 + 10):.2f}/{lat(k0 + 20):.2f}/{lat(k0 + 30):.2f} um at 10/20/30 s); "
                          f"{lat(k0 + 340):.2f} um at 340 s. Model under-predicts the published motion ~4x"))
    out.append(dict(anchor="Z motion during the same 40 s ramp",
                    literature="no Z trace given; the 6 um figure is the Cypher Z travel range, not a measurement",
                    model=f"{abs(r.d[2, k0 + 40] - r.d[2, k0]) / 1000:.2f} um at 40 s"))
    # (2) drift speed after stabilisation and settling time scale
    pa = Programme.load("A_calibration"); ra = simulate(pa, cfg, seed=1)
    kt, _, lab = pa.knots(); hs = int(kt[lab.index("hold")]); he = int(kt[lab.index("hold") + 1])
    v = np.r_[np.zeros(60), np.hypot(*(ra.d[:2, 60:] - ra.d[:2, :-60]))]
    out.append(dict(anchor="Lateral drift speed at end of a 45 min hold (60 C)",
                    literature="context only: 7 nm/min after stabilisation at 750 C in vacuum (Broekmaat et al. 2008), a different operating point",
                    model=f"{v[he - 120:he].mean():.1f} nm/min"))
    t_half = next(((i - hs) / 60 for i in range(hs, he) if v[i] < 0.1 * v[hs:hs + 120].max()), np.nan)
    out.append(dict(anchor="Time for drift speed to fall 10x after reaching the setpoint",
                    literature="context only: steep drop in the first ~800 s, stable near ~8000 s (unDrift, Dickbreder et al. 2023; liquid cell, different definition)",
                    model=f"{t_half:.0f} min"))
    out.append(dict(anchor="Heater power to ramp at 10 C/min to 80 C", literature="feasibility only: HT heater rated >10 C/min to 250 C (Bruker spec); the model's PI heater is limited to 15 W",
                    model=f"{simulate(Programme.load('B_fast_short'), cfg, seed=2).power.max():.1f} W peak (limit 15 W)"))
    out.append(dict(anchor="Cantilever resonance shift", literature="-5.2 Hz/K, cantilever +90 K at 500 C heater (Broekmaat 2008)",
                    model=f"cantilever +{ra.node('K').max() - ra.node('K')[0]:.1f} K at heater +35 K"))
    return out
