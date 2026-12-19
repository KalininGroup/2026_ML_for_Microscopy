"""Tools the Claude agent can call. They wrap the same physics functions as the non-LLM pipeline (src/sib).

Every tool takes the case id and returns JSON (or, for `look`, a PNG). Reference numbers come only from synthetic
sample-only / per-class series (agent/reference_stats.json, built by `python agent/tools.py --build-reference`), never
from dev labels, so evaluating the agent on dev is an external test.
"""
from __future__ import annotations

import base64
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sib.features import nuisance_steps, psd  # noqa: E402
from sib.io import load_cases  # noqa: E402
from sib.physics_priors import BEAM_RESISTANT, critical_dose, knockon_prob, total_dose  # noqa: E402
from sib.registration import fshift, stage_px  # noqa: E402

FEAT = ROOT / "results" / "raw" / "feat_challenge.csv"
REF = ROOT / "agent" / "reference_stats.json"
LIT = ROOT / "agent" / "literature_cache.json"
REF_COLS = ["reg_res_max_z", "reg_far_gain_max", "chi_cons_max", "chi_trim_max", "spec_chg_max", "spec_aniso_chg_max",
            "ovl_rad_max", "ovl_ani_max", "det_hot_max", "det_col_persist", "tmp_spike_gap", "spec_hk_drop",
            "spec_peak_drop", "chi_zero_slope"]


@lru_cache(maxsize=1)
def _feats() -> pd.DataFrame:
    return pd.read_csv(FEAT).set_index("case")


@lru_cache(maxsize=1)
def _ref() -> dict:
    return json.loads(REF.read_text())


@lru_cache(maxsize=1)
def _cases() -> dict:
    return {c.case: c for c in load_cases()}


def _row(case: str) -> pd.Series:
    return _feats().loc[case]


def _aux(case: str) -> dict:
    return json.loads(_row(case)["aux"])


def _ref_for(specimen: str, col: str) -> dict:
    r = _ref()["sample"].get(specimen, {}).get(col)
    return {"synthetic_sample_q50": r[0], "q95": r[1], "q99": r[2]} if r else {}


def _r(x, d=3):
    return None if x is None else round(float(x), d)


# ------------------------------------------------------------------------------------------------- tools
def get_metadata(case: str) -> dict:
    c = _cases()[case]
    f, s = c.load()
    p = stage_px(s, c.pixel_A)
    return {"case": case, "specimen": c.specimen, "kV": c.kV, "pixel_A": c.pixel_A, "frames": int(len(f)),
            "frame_interval_s": c.frame_interval_s, "dose_rate_e_per_A2_per_s": c.dose_rate,
            "counts_per_px": c.counts_per_px,
            "logged_stage_shift_px_rel_frame0 (dy,dx)": [[_r(a, 2), _r(b, 2)] for a, b in p],
            "stage_readout_error_px": _r(0.02 * 10 / c.pixel_A, 2),
            "specimen_names": {"gr": "graphene", "bio": "apoferritin in vitreous ice", "au": "Au nanoparticles on carbon",
                               "si": "Si/SiO2 interface", "sto": "SrTiO3 grain boundary", "mof": "UiO-66 MOF"}[c.specimen],
            "declared_nuisance": ("every bio series in this dataset changes at step 1->2 in all classes; that step is "
                                  "excluded from step statistics" if c.specimen == "bio" else None)}


def register_to_stage(case: str) -> dict:
    r, a = _row(case), _aux(case)
    sp = r["specimen"]
    return {"what": "measured minus logged frame shifts after sub-pixel registration near the stage log",
            "residual_px_vs_frame0_per_frame": [_r(x, 2) for x in a["res0_px"]],
            "max_residual_in_readout_sigmas": _r(r["reg_res_max_z"], 2),
            "far_shift_gain": _r(r["reg_far_gain_max"], 3),
            "far_shift_gain_meaning": "fraction by which the best shift anywhere within +-10 px beats the best shift "
                                      "allowed by the log; >0 means an unlogged move (periodic lattices give ~0.3-0.6 by "
                                      "symmetry, see reference)",
            "reference": {"max_residual_sigmas": _ref_for(sp, "reg_res_max_z"),
                          "far_shift_gain": _ref_for(sp, "reg_far_gain_max")}}


def null_test(case: str) -> dict:
    r, a = _row(case), _aux(case)
    sp = r["specimen"]
    m = a.get("step_mask", [True] * len(a["chi_cons"]))
    return {"what": "Poisson chi2 per pixel between consecutive frames after undoing the stage move (1 = identical up "
                    "to shot noise; crystals have an aliasing floor, compare with the synthetic sample-only reference)",
            "chi2_consecutive_per_step": [_r(x, 2) for x in a["chi_cons"]],
            "chi2_trimmed_per_step": [_r(x, 2) for x in a["chi_trim"]],
            "steps_used (False = declared nuisance step)": m,
            "log_chi2_trimmed_max": _r(r["chi_trim_max"], 3),
            "power_spectrum_change_per_step (whole frame, ~1 under null)": [_r(x, 2) for x in a["spec_chg"]],
            "power_spectrum_change_per_step (registered overlap only)": [_r(x, 2) for x in a.get("ovl_rad", [])],
            "reference": {"log_chi2_trimmed_max": _ref_for(sp, "chi_trim_max"),
                          "spec_chg_max": _ref_for(sp, "spec_chg_max"),
                          "ovl_rad_max": _ref_for(sp, "ovl_rad_max")}}


def frame_of_reference_test(case: str) -> dict:
    r = _row(case)
    sp = r["specimen"]
    return {"what": "each frame divided by the other frames moved into its detector coordinates: what follows the "
                    "specimen cancels, detector defects stay",
            "hot_pixels_max_per_frame": int(r["det_hot_max"]),
            "hot_pixels_seen_in_2+_frames_same_detector_xy": int(r["det_hot_persist"]),
            "column_gain_anomaly_z_persistent": _r(r["det_col_persist"], 2),
            "saturated_pixels_max": int(r["det_sat"]),
            "reference": {"column_gain_anomaly_z_persistent": _ref_for(sp, "det_col_persist"),
                          "hot_pixels_max_per_frame": _ref_for(sp, "det_hot_max")}}


def spectral_summary(case: str) -> dict:
    r, a = _row(case), _aux(case)
    sp = r["specimen"]
    return {"what": "shift-invariant power-spectrum statistics: Thon rings / defocus (radial change), astigmatism "
                    "(2nd angular harmonic change), beam damage fades high spatial frequencies first",
            "anisotropy_change_per_step (whole frame)": [_r(x, 2) for x in a["spec_aniso_chg"]],
            "anisotropy_change_per_step (registered overlap)": [_r(x, 2) for x in a.get("ovl_ani", [])],
            "highk_minus_lowk_log_power_drop_first_to_last": _r(r["spec_hk_drop"], 3),
            "bragg_peak_log_power_drop_first_to_last": _r(r["spec_peak_drop"], 3),
            "reference": {"spec_aniso_chg_max": _ref_for(sp, "spec_aniso_chg_max"),
                          "ovl_ani_max": _ref_for(sp, "ovl_ani_max"),
                          "spec_hk_drop": _ref_for(sp, "spec_hk_drop"),
                          "spec_peak_drop": _ref_for(sp, "spec_peak_drop")}}


def temporal_model(case: str) -> dict:
    r, a = _row(case), _aux(case)
    c = np.array(a["chi_cons"], float)
    m = np.array(a.get("step_mask", [True] * len(c)), bool)
    x = np.log(np.maximum(c, 1e-3))
    return {"what": "time course of the change: one step then flat looks like a knob (instrument); a change that keeps "
                    "going with dose looks like beam damage",
            "log_chi2_per_step": [_r(v, 3) for v in x],
            "steps_used": m.tolist(),
            "spike_gap (largest step minus median of the others, log)": _r(r["tmp_spike_gap"], 3),
            "best_model_BIC": "spike" if r["tmp_is_spike"] else ("trend" if r["tmp_is_trend"] else "flat"),
            "log_chi2_vs_frame0_slope_per_frame": _r(r["chi_zero_slope"], 3),
            "onset_step_guess": int(a.get("onset_guess", 1)),
            "reference": {"spike_gap": _ref()["class_medians"].get(r["specimen"], {}).get("tmp_spike_gap")}}


def physics_prior(case: str) -> dict:
    c = _cases()[case]
    D = total_dose(c.dose_rate, c.frame_interval_s)
    Dc = critical_dose(c.specimen, c.kV)
    return {"accumulated_dose_e_per_A2 (frame 0 -> 4)": _r(D, 2),
            "critical_dose_e_per_A2": None if not np.isfinite(Dc) else _r(Dc, 2),
            "dose_over_critical_dose": None if not np.isfinite(Dc) else _r(D / Dc, 3),
            "knockon_probability_logistic_in_kV": _r(knockon_prob(c.specimen, c.kV), 3),
            "material_facts (challenge README)": {"mof": "only occurs as beam damage",
                                                  "au/si/sto": "never beam damage"}.get(
                "au/si/sto" if c.specimen in BEAM_RESISTANT else c.specimen, "occurs in all three classes"),
            "sources": ["graphene knock-on threshold ~86 kV (Meyer et al. PRL 2012); logistic width 10 kV",
                        "Dc(kV) = Dc300 (beta/beta300)^2 x cryo factor (Egerton 2004/2019; TEM-view physics.js: "
                        "UiO-66 Dc300 12, apoferritin 5 with cryoProtect 4)",
                        "proteins in ice lose fine detail after ~20 e/A^2 when cold (TEM-view README)"]}


def literature(topic: str) -> dict:
    data = json.loads(LIT.read_text()) if LIT.exists() else {}
    entries = data.get("entries", [])
    t = topic.lower()
    hits = [e for e in entries if any(k in t or t in k for k in e.get("keywords", []))] or entries[:6]
    return {"status": data.get("status", "missing"), "topic": topic, "entries": hits}


def look(case: str) -> tuple[dict, str]:
    """PNG panel: frames, registered step differences (z), power spectra of first and last frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = _cases()[case]
    f, s = c.load()
    a = _aux(case)
    sh = np.array(a["shifts"])
    n = len(f)
    fig, ax = plt.subplots(3, n, figsize=(2.2 * n, 6.8))
    for k in range(n):
        lo, hi = np.percentile(f[k], [1, 99])
        ax[0, k].imshow(f[k], cmap="gray", vmin=lo, vmax=hi)
        ax[0, k].set_title(f"frame {k}", fontsize=8)
        if k > 0:
            d = sh[k] - sh[k - 1]
            b = fshift(f[k], *d)
            t = int(np.ceil(np.abs(d).max())) + 3
            z = (f[k - 1] - b * f[k - 1].mean() / b.mean()) / np.sqrt(f[k - 1].mean() * 2)
            ax[1, k].imshow(z[t:-t, t:-t], cmap="RdBu_r", vmin=-4, vmax=4)
            ax[1, k].set_title(f"diff {k - 1}->{k} (z)", fontsize=8)
        P = np.log(np.fft.fftshift(psd(f[k])) + 1e-3)
        ax[2, k].imshow(P, cmap="magma", vmin=np.percentile(P, 5), vmax=np.percentile(P, 99.8))
        ax[2, k].set_title(f"log PSD {k}", fontsize=8)
    ax[1, 0].text(0.5, 0.5, "registered\ndifferences\n(stage undone)", ha="center", va="center", fontsize=8)
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"{case}: {c.specimen}, {int(c.kV)} kV", fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72)
    plt.close(fig)
    return {"panel": "row 1 raw frames, row 2 registered differences between consecutive frames in Poisson z units "
                     "(gray-ish noise = nothing changed; structure = change; a fixed line/dots = detector), row 3 log "
                     "power spectra"}, base64.standard_b64encode(buf.getvalue()).decode()


TOOLS = {"get_metadata": get_metadata, "register_to_stage": register_to_stage, "null_test": null_test,
         "frame_of_reference_test": frame_of_reference_test, "spectral_summary": spectral_summary,
         "temporal_model": temporal_model, "physics_prior": physics_prior, "literature": literature, "look": look}

_CASE = {"type": "object", "properties": {"case": {"type": "string"}}, "required": ["case"], "additionalProperties": False}
TOOL_SPECS = [
    {"name": "get_metadata", "description": "Specimen, kV, pixel size, dose rate, counts per pixel and the logged stage moves of the series.", "input_schema": _CASE},
    {"name": "register_to_stage", "description": "Undo the logged stage moves by sub-pixel registration; reports drift the log does not show, with synthetic sample-only reference values.", "input_schema": _CASE},
    {"name": "null_test", "description": "Poisson null test: chi2 per pixel of consecutive registered frames and power-spectrum changes, with synthetic sample-only reference quantiles for this specimen.", "input_schema": _CASE},
    {"name": "frame_of_reference_test", "description": "Detector-defect test: hot pixels and column-gain anomalies that stay in detector coordinates while the specimen moves.", "input_schema": _CASE},
    {"name": "spectral_summary", "description": "Shift-invariant spectral statistics: anisotropy (astigmatism), high-k vs low-k power and Bragg-peak power over the series.", "input_schema": _CASE},
    {"name": "temporal_model", "description": "Time course of the per-step change: flat, one step (knob), or progressive (dose); onset guess.", "input_schema": _CASE},
    {"name": "physics_prior", "description": "Declared physics priors: accumulated dose vs critical dose, graphene knock-on probability, material facts from the challenge README, with sources.", "input_schema": _CASE},
    {"name": "literature", "description": "Cached literature notes (with citations) on a topic such as 'knock-on graphene', 'cryo critical dose', 'astigmatism detection', 'detector defects', 'drift correction'.",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"], "additionalProperties": False}},
    {"name": "look", "description": "Returns a PNG panel: raw frames, registered consecutive differences (z units) and log power spectra.", "input_schema": _CASE},
]


def build_reference(sim_paths):
    """Per-specimen quantiles of synthetic sample-only series and per-class medians (no dev labels)."""
    sim = pd.concat([pd.read_csv(p) for p in sim_paths], ignore_index=True)
    sim = sim[sim.get("error").isna()] if "error" in sim else sim
    out = {"sample": {}, "class_medians": {}, "source": [str(p) for p in sim_paths]}
    for sp, g in sim[sim.label == "sample"].groupby("specimen"):
        out["sample"][sp] = {c: [round(float(g[c].quantile(q)), 3) for q in (0.5, 0.95, 0.99)] for c in REF_COLS}
    for sp, g in sim.groupby("specimen"):
        out["class_medians"][sp] = {c: {lab: round(float(h[c].median()), 3) for lab, h in g.groupby("label")}
                                    for c in REF_COLS}
    REF.write_text(json.dumps(out, indent=1))
    print("wrote", REF)


if __name__ == "__main__":
    if "--build-reference" in sys.argv:
        build_reference([ROOT / "results/raw/feat_v1.csv", ROOT / "results/raw/feat_v2.csv"])
