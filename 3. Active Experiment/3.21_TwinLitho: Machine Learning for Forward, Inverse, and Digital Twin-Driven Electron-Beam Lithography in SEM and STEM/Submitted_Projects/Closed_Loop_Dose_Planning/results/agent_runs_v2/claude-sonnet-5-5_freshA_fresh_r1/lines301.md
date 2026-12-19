TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.241, "Dice": 0.3883, "edge_nm": 0.992, "pattern_present": true, "missed_px": 585, "extra_px": 549, "target_px": 945, "area_ratio": 0.962, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.9619, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.397, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift (the observed shift is 3,-1 px, but the belief says 2,-1). Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.15}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.456}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 945, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 10, "mean_dose": 0.456, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.15}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief (drift dx=2, dy=-1, gain 1.0, core 1.10 nm). It had IoU 0.241, mainly because of a drift error: the pattern was shifted 3 px in x, and the nominal plan only compensated for 2. Calibration gave dx=5, dy=-2, gain 0.86 and core 1.15 nm, so the process was also slightly underexposed (lower gain) and a bit blurrier than assumed. After I replanned with the fitted belief, the second exposure reached IoU 1.0 with no missed or extra pixels and zero shift."})
  -> {"ok": true}

IoU per exposure: [0.241, 1.0]
Diagnosis: The first exposure used the nominal belief (drift dx=2, dy=-1, gain 1.0, core 1.10 nm). It had IoU 0.241, mainly because of a drift error: the pattern was shifted 3 px in x, and the nominal plan only compensated for 2. Calibration gave dx=5, dy=-2, gain 0.86 and core 1.15 nm, so the process was also slightly underexposed (lower gain) and a bit blurrier than assumed. After I replanned with the fitted belief, the second exposure reached IoU 1.0 with no missed or extra pixels and zero shift.