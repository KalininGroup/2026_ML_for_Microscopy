TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.1757, "Dice": 0.2988, "edge_nm": 0.586, "pattern_present": true, "missed_px": 779, "extra_px": 0, "target_px": 945, "area_ratio": 0.176, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.1757, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.397, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure: only 17.6% of the target area developed and nothing extra. Calibrating next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.552}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9915, "Dice": 0.9957, "edge_nm": 0.005, "pattern_present": true, "missed_px": 8, "extra_px": 0, "target_px": 945, "area_ratio": 0.992, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9915, "extra_near_edge_fraction": 0.0, "saturated_px": 29, "mean_dose": 0.552, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief (drift 2,-1, gain 1.0, core 1.1 nm). It was underexposed: IoU 0.176, area ratio 0.18, and nothing extra developed. Calibration fitted drift (0,1), gain 0.8 and core blur 1.5 nm. After replanning with that belief, IoU rose to 0.9915, with 8 missed pixels and no extra pixels. I stopped there so the last exposure stays the good one."})
  -> {"ok": true}

IoU per exposure: [0.1757, 0.9915]
Diagnosis: The first exposure was planned at the nominal belief (drift 2,-1, gain 1.0, core 1.1 nm). It was underexposed: IoU 0.176, area ratio 0.18, and nothing extra developed. Calibration fitted drift (0,1), gain 0.8 and core blur 1.5 nm. After replanning with that belief, IoU rose to 0.9915, with 8 missed pixels and no extra pixels. I stopped there so the last exposure stays the good one.