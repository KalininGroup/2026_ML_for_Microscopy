TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.1746, "Dice": 0.2973, "edge_nm": 0.593, "pattern_present": true, "missed_px": 1300, "extra_px": 0, "target_px": 1575, "area_ratio": 0.175, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.1746, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.62, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure: only 17.5% of the target area developed, and there are no extra pixels. I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.72, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.941}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.864, "Dice": 0.927, "edge_nm": 0.188, "pattern_present": true, "missed_px": 0, "extra_px": 248, "target_px": 1575, "area_ratio": 1.157, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.864, "extra_near_edge_fraction": 0.0, "saturated_px": 44, "mean_dose": 0.941, "believed": {"dx": 0, "dy": 1, "gain": 0.72, "core_nm": 1.35}}
CLAUDE: Overexposure is the error now: there are 248 extra pixels. I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 1, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.849}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1575, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 286, "mean_dose": 0.849, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief and came out badly underexposed. Only 17.5% of the target developed (IoU 0.17). The calibrated twin showed the true drift was about (0,+1) px, not (2,-1). It also showed lower gain and wider blur than nominal. After replanning, the second exposure overshot (IoU 0.86, 248 extra pixels) because the gain and blur estimates were still rough. Recalibrating on both exposures gave gain 0.80, core blur 1.5 nm and drift (0,1). Replanning with that belief gave IoU 1.0 on exposure 3, with no missed pixels and no extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.1746, 0.864, 1.0]
Diagnosis: The first exposure was planned at the nominal belief and came out badly underexposed. Only 17.5% of the target developed (IoU 0.17). The calibrated twin showed the true drift was about (0,+1) px, not (2,-1). It also showed lower gain and wider blur than nominal. After replanning, the second exposure overshot (IoU 0.86, 248 extra pixels) because the gain and blur estimates were still rough. Recalibrating on both exposures gave gain 0.80, core blur 1.5 nm and drift (0,1). Replanning with that belief gave IoU 1.0 on exposure 3, with no missed pixels and no extra pixels.