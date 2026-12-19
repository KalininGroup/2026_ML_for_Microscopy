TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.1454, "Dice": 0.2538, "edge_nm": 1.306, "pattern_present": true, "missed_px": 1791, "extra_px": 1166, "target_px": 2294, "area_ratio": 0.728, "shift_px": {"sx": -5, "sy": 0}, "iou_after_shift_fix": 0.7276, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.836, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a shift of about -5 px in x: this looks like drift error. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.011}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9956, "Dice": 0.9978, "edge_nm": 0.004, "pattern_present": true, "missed_px": 10, "extra_px": 0, "target_px": 2294, "area_ratio": 0.996, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9956, "extra_near_edge_fraction": 0.0, "saturated_px": 31, "mean_dose": 1.011, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief, and the process didn't match it. There was a drift error of about -5 px in x, plus lower gain and more blur than assumed. IoU was 0.145. Calibration fitted dx=-3, dy=-2, gain 0.85 and core 1.4 nm. After replanning with that belief, IoU rose to 0.9956, with 10 missed pixels, 0 extra pixels and zero shift. I stopped there, because another speculative change risked lowering the score."})
  -> {"ok": true}

IoU per exposure: [0.1454, 0.9956]
Diagnosis: The first exposure used the nominal belief, and the process didn't match it. There was a drift error of about -5 px in x, plus lower gain and more blur than assumed. IoU was 0.145. Calibration fitted dx=-3, dy=-2, gain 0.85 and core 1.4 nm. After replanning with that belief, IoU rose to 0.9956, with 10 missed pixels, 0 extra pixels and zero shift. I stopped there, because another speculative change risked lowering the score.