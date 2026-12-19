#!/usr/bin/env python
"""Run the correlative engine on every (or selected) sample/field and write outputs.

Usage:  python scripts/02_run_engine.py [sample[/field] ...]
        e.g. python scripts/02_run_engine.py brass/main polymer
Outputs: outputs/<sample>/<field>/{metrics.json, rois.json, registration.png,
         topography_comparison.png, render_overview_*.png, spectrum_*.png}
         outputs/engine_summary.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from correlative_engine import CorrelativeToolbox, LOADERS, OUT_ROOT, json_default  # noqa: E402

tb = CorrelativeToolbox(verbose=True)
targets = sys.argv[1:] or list(LOADERS)
summary = {}
for t in targets:
    sample, _, only = t.partition("/")
    for entry in tb.list_fields():
        if entry["sample"] != sample or (only and entry["field"] != only):
            continue
        f = entry["field"]
        t0 = time.time()
        print(f"\n=== {sample}/{f}")
        fs = tb.field_summary(sample, f)
        reg = tb.registration_report(sample, f)
        topo = tb.topography_report(sample, f)
        tb.render(sample, f, name="overview")
        maps = [m for m in ("attribution", "bsd_afm_resid_rms", "eds_zn_fraction", "afm_h_z") if m in fs["available_maps"]]
        if maps:
            tb.render(sample, f, channels=maps, name="evidence")
        rois = tb.list_rois(sample, f, top_k=8)
        if rois:
            tb.render(sample, f, roi_id=rois[0]["roi_id"])
        spec = tb.spectrum(sample, f) if entry["has_eds_cube"] else None
        summary[f"{sample}/{f}"] = {
            "seconds": round(time.time() - t0, 1),
            "registration": {g: {k: r.get(k) for k in ("accepted", "method", "dx_um", "dy_um", "scale", "peak_ncc",
                                                       "peak_z", "sigma_um", "sigma_total_um")}
                             for g, r in reg["registration"].items()},
            "anchor_check": reg.get("comparison_with_provided_anchor"),
            "topography": {k: topo.get(k) for k in ("physics_model", "ridge_model", "height_comparison", "attribution")}
            if topo.get("available") else topo,
            "top_rois": rois,
            "full_field_peaks": [p["candidates"][:1] + [p["significance_sigma"]] for p in (spec or {}).get("peaks", [])],
        }
        print(f"  ROIs: {fs['n_rois']}  top: " + "; ".join(
            f"#{r['roi_id']} {r['labels'][0]} prio={r['priority']} unc={r['uncertainty']} -> {r['top_recommendation']}"
            for r in rois[:3]))
        print(f"  done in {time.time() - t0:.1f}s")
(OUT_ROOT / "engine_summary.json").write_text(json.dumps(summary, indent=1, default=json_default))
print(f"\nwrote {OUT_ROOT / 'engine_summary.json'}")
