"""Save and load every fitted quantity of one calibrated instrument, so predictions can be replayed without
refitting (outputs/fitted_models.json holds one entry per instrument).

    from drifttwin.models import load_calibration
    cal = load_calibration("outputs/fitted_models.json", instrument=-1)   # -1 = nominal
"""
from __future__ import annotations

import json

import numpy as np

from . import correct as C
from .twin import LINKS, NODES, Twin

STATE_ORDER = {"twin_nodes": NODES, "twin_links": [list(x) for x in LINKS],
               "units": {"twin_D": "nm/K rows x,y,z", "heathist_W": "nm per K of heater rise / feature",
                         "heathist_q": "nm^2/s", "sample_T_w": "K per K of heater rise / feature"},
               "heathist_taus_s": list(C.HH_TAUS_S), "sensreg_lags_min": [], "lagreg_lags_min": [2, 10, 40]}


def to_dict(cal, instrument=-1):
    tw = cal.twin
    return dict(instrument=instrument, sensors=list(cal.sensors), kf=cal.kf, sd_scale=np.asarray(cal.sd_scale).tolist(),
                twin_logmult=tw.logmult.tolist(), twin_D=tw.D.tolist(), sensor_gain=tw.sensor_gain,
                f0_gain=float(tw.f0_gain), cool_law=list(tw.cool_law), heathist_W=cal.heathist.W.tolist(),
                heathist_q=np.asarray(cal.hh_q).tolist(), sample_T_w=cal.sample_T.w.tolist(),
                sensreg_W=cal.sensreg.W.tolist(), lagreg_W=cal.lagreg.W.tolist(), state_order=STATE_ORDER)


def from_dict(d):
    from .evaluate import Calibration
    tw = Twin(logmult=np.array(d["twin_logmult"]), D=np.array(d["twin_D"]), sensor_gain=dict(d["sensor_gain"]),
              f0_gain=d.get("f0_gain", Twin().f0_gain), cool_law=tuple(d["cool_law"]))
    hh = C.HeaterHistory(); hh.W = np.array(d["heathist_W"])
    st = C.SampleTemperature(); st.w = np.array(d["sample_T_w"])
    sr = C.SensorRegression(); sr.W = np.array(d["sensreg_W"])
    lr = C.SensorRegression(lags_min=(2, 10, 40)); lr.W = np.array(d["lagreg_W"])
    kf = dict(d["kf"]); kf["q_v"] = tuple(kf["q_v"])
    return Calibration(twin=tw, sensreg=sr, lagreg=lr, heathist=hh, kf=kf, sensors=tuple(d.get("sensors", ("H", "B1", "B3", "G2"))),
                       calib_score=float("nan"), sd_scale=np.array(d["sd_scale"]), hh_q=np.array(d["heathist_q"]),
                       sample_T=st)


def load_calibration(path, instrument=-1):
    data = json.loads(open(path).read())
    for d in data["instruments"]:
        if d["instrument"] == instrument:
            return from_dict(d)
    raise KeyError(instrument)
