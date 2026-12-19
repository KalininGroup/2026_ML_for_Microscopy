TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 364, "extra_px": 0, "target_px": 364, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 34, "mean_dose": 0.299, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Calibration has nothing to fit, so I'll lower the believed gain and widen the core blur.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.435}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0, "Dice": 0.0, "edge_nm": 1.553, "pattern_present": true, "missed_px": 364, "extra_px": 121, "target_px": 364, "area_ratio": 0.332, "shift_px": {"sx": -2, "sy": 3}, "iou_after_shift_fix": 0.3324, "extra_near_edge_fraction": 0.0, "saturated_px": 365, "mean_dose": 0.435, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed, but it's shifted. Time to calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.6, "core_nm": 1.1}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.548}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.6766, "Dice": 0.8071, "edge_nm": 0.244, "pattern_present": true, "missed_px": 0, "extra_px": 174, "target_px": 364, "area_ratio": 1.478, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6766, "extra_near_edge_fraction": 0.0, "saturated_px": 105, "mean_dose": 0.548, "believed": {"dx": -1, "dy": 2, "gain": 0.6, "core_nm": 1.1}}
CLAUDE: Drift is now fixed, but the pattern is overexposed (area ratio 1.48). I'll recalibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.477}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9891, "Dice": 0.9945, "edge_nm": 0.008, "pattern_present": true, "missed_px": 0, "extra_px": 4, "target_px": 364, "area_ratio": 1.011, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9891, "extra_near_edge_fraction": 0.0, "saturated_px": 373, "mean_dose": 0.477, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The nominal plan was underexposed, so nothing developed. The true drift was about (-1, +2) px, not (2, -1). The true gain was lower than nominal, and the core blur was wider. After I lowered the gain and widened the blur by hand, a pattern appeared but sat off-target. Calibration then recovered the drift, and a second calibration gave gain 0.82 and core 1.45 nm. The first calibration's gain of 0.6 made the plan overexpose (area ratio 1.48, IoU 0.68). Replanning with the second fit gave IoU 0.989, area ratio 1.01 and 4 extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0, 0.6766, 0.9891]
Diagnosis: The nominal plan was underexposed, so nothing developed. The true drift was about (-1, +2) px, not (2, -1). The true gain was lower than nominal, and the core blur was wider. After I lowered the gain and widened the blur by hand, a pattern appeared but sat off-target. Calibration then recovered the drift, and a second calibration gave gain 0.82 and core 1.45 nm. The first calibration's gain of 0.6 made the plan overexpose (area ratio 1.48, IoU 0.68). Replanning with the second fit gave IoU 0.989, area ratio 1.01 and 4 extra pixels.