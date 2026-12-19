TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0715, "Dice": 0.1335, "edge_nm": 0.881, "pattern_present": true, "missed_px": 474, "extra_px": 175, "target_px": 524, "area_ratio": 0.429, "shift_px": {"sx": 3, "sy": 0}, "iou_after_shift_fix": 0.4294, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.34, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a shift of about (3, 0) px and low area. This looks like drift plus underexposure. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.82, "core_nm": 1.1}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.434}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 524, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 79, "mean_dose": 0.434, "believed": {"dx": 5, "dy": -2, "gain": 0.82, "core_nm": 1.1}}
TOOL finish({"diagnosis": "The first exposure, planned at nominal belief, had IoU 0.07. The process had more drift than assumed: the fit gave dx=5, dy=-2 px against the nominal dx=2, dy=-1. It also had lower gain, fitted at 0.82, so the pattern was underexposed (area ratio 0.43). I calibrated the twin on the first exposure and replanned for 80 steps. The second exposure gave IoU 1.0, with no missed or extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0715, 1.0]
Diagnosis: The first exposure, planned at nominal belief, had IoU 0.07. The process had more drift than assumed: the fit gave dx=5, dy=-2 px against the nominal dx=2, dy=-1. It also had lower gain, fitted at 0.82, so the pattern was underexposed (area ratio 0.43). I calibrated the twin on the first exposure and replanned for 80 steps. The second exposure gave IoU 1.0, with no missed or extra pixels.