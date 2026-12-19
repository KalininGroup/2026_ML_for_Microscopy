"""Interpretable, overlapping feedback states from one line's features and a reference.

Evidence used (from the saved C4/A runs and the AC240 gain map, see docs/C4_report_methods.md):
* a = amp_err * K (tracking demand) is constant within 1-5 % line to line in a stable frame and
  across gains in the stable region; a genuine loop instability raises it 2-4x in one line.
* hf_frac (share of error power in the upper half band) went 0.2 -> 0.8 on unstable lines of
  the gain map, but is 0.4-0.65 on the flat sample at every gain (spatially white roughness),
  where lag1 is also negative (-0.1 to -0.5) with no instability: lag1 alone is not evidence.
* MaxForce jumps by 10-100x on unstable lines; single topographic impacts (blazed walls) give
  spikes at any gain.

States (several may hold at once):
  OSC_SEVERE   growth >= 2 with force/HF/lag2 evidence, or growth >= 3
  OSC_WARN     growth >= 1.3 with HF rise, lag1 drop, ring rise or force rise
  NOISE_HF     error dominated by high-frequency content with no growth (flat/rough surface)
  UNDER        smooth (lag1 > 0.25), no growth, gain below its verified value, error above floor
  TRACK_LOSS   amplitude near free on > 2 % of pixels
  FORCE        f99 above the budget, or a spike above 3x the budget
  STABLE       none of OSC_*, TRACK_LOSS, FORCE
"""
from __future__ import annotations

from dataclasses import dataclass

NM, NN = 1e-9, 1e-9


@dataclass
class StateConfig:
    f_budget: float = 5 * NN
    sev_growth: float = 2.0
    sev_growth_alone: float = 3.0
    warn_growth: float = 1.3
    hf_rise: float = 0.12
    hf_rise_sev: float = 0.25
    lag1_drop: float = 0.2
    ring_rise: float = 1.25
    lag2_sev: float = -0.3
    noise_hf: float = 0.4
    under_lag1: float = 0.25
    under_rel: float = 0.01
    loss_frac: float = 0.02


def reference(lines: list[dict]) -> dict:
    """Robust reference from clean lines at one operating point (medians)."""
    import numpy as np

    def med(k):
        v = [x[k] for x in lines if x.get(k) is not None]
        return float(np.median(v)) if v else None
    return {k: med(k) for k in ("a_demand", "hf_frac", "lag1", "ring", "fmax", "f99", "tr_rt", "relief",
                                "noise_est", "amp_err_rel", "slope_p95")}


def growth(f: dict, ref: dict) -> float | None:
    if f.get("a_demand") is None or not ref.get("a_demand"):
        return None
    return f["a_demand"] / ref["a_demand"]


def diagnose(f: dict, ref: dict, cfg: StateConfig, gain=None, gain_ok=None) -> dict:
    g = growth(f, ref)
    ev = {"growth": g}
    hf_up = (f.get("hf_frac") or 0) - (ref.get("hf_frac") or 0) if f.get("hf_frac") is not None else 0.0
    l1_drop = (ref.get("lag1") or 0) - (f.get("lag1") or 0) if f.get("lag1") is not None else 0.0
    ring_up = (f.get("ring") or 0) / max(ref.get("ring") or 1e-9, 1e-9) if f.get("ring") is not None else 1.0
    f_ref = max(ref.get("fmax") or 0, 3 * (ref.get("f99") or 0))
    force_up = (f.get("fmax") or 0) > f_ref + 1 * NN
    ev.update(hf_up=hf_up, lag1_drop=l1_drop, ring_up=ring_up, force_up=force_up)
    st = set()
    if g is not None:
        sev_ev = force_up or hf_up >= cfg.hf_rise_sev or (f.get("lag2") is not None and f["lag2"] < cfg.lag2_sev)
        if g >= cfg.sev_growth_alone or (g >= cfg.sev_growth and sev_ev):
            st.add("OSC_SEVERE")
        elif g >= cfg.warn_growth and (hf_up >= cfg.hf_rise or l1_drop >= cfg.lag1_drop or ring_up >= cfg.ring_rise
                                       or force_up):
            st.add("OSC_WARN")
        if (f.get("hf_frac") or 0) >= cfg.noise_hf and g < cfg.warn_growth:
            st.add("NOISE_HF")
        if (f.get("lag1") or 0) > cfg.under_lag1 and g < cfg.warn_growth and gain and gain_ok \
                and gain < 0.95 * gain_ok and (f.get("amp_err_rel") or 0) > cfg.under_rel:
            st.add("UNDER")
    if (f.get("tracking_loss_frac") or 0) > cfg.loss_frac:
        st.add("TRACK_LOSS")
    if (f.get("f99") or 0) > cfg.f_budget or (f.get("fmax") or 0) > 3 * cfg.f_budget:
        st.add("FORCE")
    if not st & {"OSC_SEVERE", "OSC_WARN", "TRACK_LOSS", "FORCE"}:
        st.add("STABLE")
    return {"states": sorted(st), "evidence": ev}
