"""Export the calibrated twin and the virtual instrument for the in-browser twin (web/).

python -m drifttwin.export_web   -> web/twin_data.json, web/golden.json, web/index.html (self-contained)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import correct as C
from .evaluate import calibrate
from .instrument import load_config, simulate
from .observe import observe
from .programme import Programme
from .scan import Sample

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"


def twin_payload(cal):
    tw = cal.twin
    Ad, bd = tw.discrete(); Cd, hd = tw.output_rows()
    from .twin import NODES, SENSOR_NODE
    return {"nodes": NODES, "Ad": Ad.tolist(), "bd": bd.tolist(), "Cd": Cd.tolist(), "hd": hd.tolist(),
            "sensor_gain": tw.sensor_gain, "sensor_node": SENSOR_NODE, "f0_gain": tw.f0_gain,
            "cool_law": list(tw.cool_law), "kf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cal.kf.items()},
            "sd_scale": cal.sd_scale.tolist(), "sensors": list(cal.sensors),
            "tau_min": tw.time_constants_min().tolist(),
            "sensreg_W": cal.sensreg.W.tolist(), "heathist_W": cal.heathist.W.tolist(), "heathist_taus": list(cal.heathist.taus), "lagreg_W": cal.lagreg.W.tolist(), "lagreg_lags": list(cal.lagreg.lags),
            "heathist_q": cal.hh_q.tolist()}


def golden(cal, cfg):
    prog = Programme.load("B_fast_short")
    run = simulate(prog, cfg, noiseless=True)
    obs = observe(run, sensors=cal.sensors, noiseless=True)
    c = C.kalman(obs, cal.twin, **cal.kf)
    sr = C.with_ztrack(cal.sensreg.forecast(obs), obs)
    hh = C.with_ztrack(cal.heathist.forecast(obs), obs)
    hw = C.heathist_weighted(cal.heathist, obs, cal.hh_q)
    k = np.arange(0, len(run.t), 97)
    return {"programme": prog.to_dict(), "k": k.tolist(), "d": run.d[:, k].round(6).tolist(),
            "H": run.sensors["H"][k].round(6).tolist(), "B1": run.sensors["B1"][k].round(6).tolist(),
            "c_twin": c[:, k].round(6).tolist(), "c_sensreg": sr[:, k].round(6).tolist(),
            "c_heathist": hh[:, k].round(6).tolist(), "c_heathist_w": hw[:, k].round(6).tolist()}


def main():
    WEB.mkdir(exist_ok=True)
    cfg = load_config()
    cal = calibrate(cfg, seed=1)
    s = Sample()
    data = {"cfg": cfg, "twin": twin_payload(cal),
            "sample": {"pitch": s.pitch, "side": s.side, "height": s.height, "edge": s.edge,
                       "px": s.px.tolist(), "py": s.py.tolist(), "ph": s.ph.tolist(), "pr": s.pr.tolist()},
            "programmes": {n: Programme.load(n).to_dict() for n in
                           ["A_calibration", "B_fast_short", "C_slow_long", "D_repeat_cycles", "E_staircase"]}}
    summ = ROOT / "outputs" / "summary.json"
    if summ.exists():
        S = json.loads(summ.read_text())
        data["headline"] = {"pre": S["pre-declared"], "refs": [r for r in S["reference_frequency"]
                                                               if r["set"] == "pre-declared"], "v3": S.get("v3", {})}
    (WEB / "twin_data.json").write_text(json.dumps(data))
    (WEB / "golden.json").write_text(json.dumps(golden(cal, cfg)))
    build_page()


def build_page():
    """Inline engine.js and twin_data.json into template.html -> index.html (one self-contained file)."""
    tpl = (WEB / "template.html").read_text()
    eng = (WEB / "engine.js").read_text()
    data = (WEB / "twin_data.json").read_text()
    html = tpl.replace("/*ENGINE*/", eng).replace("/*DATA*/null", data)
    (WEB / "index.html").write_text(html)
    print(f"web/index.html {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
