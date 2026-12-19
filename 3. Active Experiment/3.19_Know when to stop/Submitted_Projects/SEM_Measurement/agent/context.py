"""Episode context for the agent, derived ONLY from training specimens.

- segmenter_training_conditions: which instrument conditions the segmenter saw (from its config).
- similar_training_regions: per-tile reference fractions of regions with the same etching and kind
  in the segmenter's TRAINING specimens (training labels: allowed).
  It is asserted that the episode's specimen is not among them.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.ds_common import load_episodes, tile_label  # noqa: E402

TRAIN_CONDITIONS = {
    "subset_v1": "only Helios NanoLab at 10 kV (bse/se, low/high dwell) of the training specimens",
    "full_v1": ("all microscopes (Helios NanoLab, Helios G4 PFIB CXe, VEGA3 XMH, Zeiss Gemini), 5/10/20 kV and "
                "all detectors, but only for the training specimens (never this specimen)"),
}


@lru_cache(maxsize=1)
def _ref_table():
    out = {}
    for e in load_episodes(False):
        if e["stratum"] == "in_domain":  # same mask for all conditions of the region
            out.setdefault((e["specimen"], e["etching"], e["kind"]), []).append(round(float(tile_label(e).mean()), 2))
    return out


def episode_context(ep, train_specimens, config, cal=None):
    assert ep["specimen"] not in train_specimens, "fuga: el espécimen del episodio está en el entrenamiento"
    t = _ref_table()
    sim = {s: sorted(t[(s, ep["etching"], ep["kind"])]) for s in train_specimens}
    allv = [v for vs in sim.values() for v in vs]
    seen = (ep["sem"] == "Helios NanoLab" and ep["kv"] == 10000) if config == "subset_v1" else True
    out = {"segmenter_training_conditions": TRAIN_CONDITIONS[config], "condition_seen_by_segmenter": seen,
            "similar_training_regions": {
                "what": (f"reference carbide fraction of the four 512 tiles of {ep['etching']}-etched {ep['kind']} "
                         "regions in each training specimen (different heat-treatment states; tiles vary a lot)"),
                "by_specimen_state": sim, "median": round(float(np.median(allv)), 2)}}
    if cal is not None:  # cross-fit rates of the fold's calibrator (no held-out), same as calibrated_rule
        out["crossfit_view_accuracy"] = {
            v: {"p_within_5pp": round(cal["priors"].get((ep["sem"], ep["kv"], v), float("nan")), 2),
                "n": int(cal["counts"].get((ep["sem"], ep["kv"], v), 0))} for v in ep["views"]}
    return out
