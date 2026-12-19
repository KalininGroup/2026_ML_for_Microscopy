"""Whitelisted access to the real STM panels: spectra and instrument calibration only.

The blind fit must not see the twist angle measured by the authors. This loader therefore copies a fixed list of
array names and calibration fields and nothing else; any angle-like key is ignored and never returned.
Two scans of Wong 2020 Device A (Fig. 1c low/high resolution) and two of Oh 2021 Device A (Fig. 1c, 1d) are used.
The two devices are never pooled.
"""
import json
import re
import numpy as np
from cascade_hunters.io import data_dir

PANELS = (("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("oh2021", "fig1c"), ("oh2021", "fig1d"))
PAIRS = {"wong2020": ("fig1c_low_res", "fig1c_high_res"), "oh2021": ("fig1c", "fig1d")}
ARRAYS = ("bias", "gate", "didv")                                   # the only arrays read
FIELDS = ("gate_to_filling", "temperature_K", "lockin", "setpoint", "site", "field_T")   # the only meta fields read
FORBIDDEN = ("twist", "angle", "theta")


def _first_number(text):
    return float(re.search(r"[-+]?\d*\.?\d+", str(text)).group())


def load_panel(dataset, panel):
    """dict(bias [mV], gate [V], didv (n_bias, n_gate), V_cnp [V], dV [V per nu], T_K, V_mod [mV peak], key)."""
    d = data_dir() / "experiment" / dataset
    with np.load(d / f"{panel}.npz", allow_pickle=False) as r:
        out = {k: np.asarray(r[k], float) for k in ARRAYS}
    pm = json.loads((d / "meta.json").read_text()).get("panels", {}).get(panel, {})
    safe = {k: pm[k] for k in FIELDS if k in pm}
    assert not any(f in k.lower() for k in safe for f in FORBIDDEN), "angle-like field leaked through the whitelist"
    cal = {k: float(v) for k, v in safe["gate_to_filling"].items() if k in ("V_g_nu_minus4", "V_g_nu_plus4")}
    vrms = float(re.search(r"V_rms\s*=\s*([\d.]+)\s*mV", safe["lockin"]).group(1))
    out.update(dataset=dataset, panel=panel, key=f"{dataset}/{panel}",
               V_cnp=0.5 * (cal["V_g_nu_minus4"] + cal["V_g_nu_plus4"]),
               dV=(cal["V_g_nu_plus4"] - cal["V_g_nu_minus4"]) / 8.0,
               T_K=_first_number(safe["temperature_K"]), V_mod=float(np.sqrt(2.0) * vrms),
               site=safe.get("site"), field_T=safe.get("field_T"), setpoint=safe.get("setpoint"))
    assert out["didv"].shape == (len(out["bias"]), len(out["gate"]))
    return out


def nominal_nu(p, gate=None):
    """Filling from the published gate calibration of the panel (linear map)."""
    return ((p["gate"] if gate is None else np.asarray(gate, float)) - p["V_cnp"]) / p["dV"]
