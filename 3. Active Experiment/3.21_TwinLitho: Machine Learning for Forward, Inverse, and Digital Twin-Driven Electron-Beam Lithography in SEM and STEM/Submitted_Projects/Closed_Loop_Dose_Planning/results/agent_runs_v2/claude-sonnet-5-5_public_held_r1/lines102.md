TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5285, "Dice": 0.6915, "edge_nm": 0.955, "pattern_present": true, "missed_px": 696, "extra_px": 594, "target_px": 2142, "area_ratio": 0.952, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.9524, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.83, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift mismatch (the observed shift is about (2, 1) px, while the belief is (2, -1)). Calibrating next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.934}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9995, "Dice": 0.9998, "edge_nm": 0.0, "pattern_present": true, "missed_px": 1, "extra_px": 0, "target_px": 2142, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9995, "extra_near_edge_fraction": 0.0, "saturated_px": 311, "mean_dose": 0.934, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}}
TOOL finish({"diagnosis": "The first exposure, planned at nominal belief, was off in two ways. The drift was wrong (the real drift was about dx=4, dy=0 px, not the nominal 2, -1), and the process was underexposed (fitted gain 0.87) with a wider core blur (about 1.35 nm). IoU was 0.53. I calibrated the twin on that exposure and replanned with 80 steps. The second exposure reached IoU 0.9995 with 1 missed pixel and no extra pixels, so I stopped there."})
  -> {"ok": true}

IoU per exposure: [0.5285, 0.9995]
Diagnosis: The first exposure, planned at nominal belief, was off in two ways. The drift was wrong (the real drift was about dx=4, dy=0 px, not the nominal 2, -1), and the process was underexposed (fitted gain 0.87) with a wider core blur (about 1.35 nm). IoU was 0.53. I calibrated the twin on that exposure and replanned with 80 steps. The second exposure reached IoU 0.9995 with 1 missed pixel and no extra pixels, so I stopped there.