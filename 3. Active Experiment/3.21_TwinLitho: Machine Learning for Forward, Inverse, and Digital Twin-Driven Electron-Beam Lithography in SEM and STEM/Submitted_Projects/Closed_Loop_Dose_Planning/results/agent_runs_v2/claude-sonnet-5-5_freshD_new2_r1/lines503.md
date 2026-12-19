TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5446, "Dice": 0.7051, "edge_nm": 1.611, "pattern_present": true, "missed_px": 701, "extra_px": 9, "target_px": 1550, "area_ratio": 0.554, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.5535, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.684, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure (area ratio 0.55, with many missed pixels and few extra). Calibrating next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.15}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.064}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.7948, "Dice": 0.8857, "edge_nm": 0.305, "pattern_present": true, "missed_px": 8, "extra_px": 390, "target_px": 1550, "area_ratio": 1.246, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7948, "extra_near_edge_fraction": 0.0, "saturated_px": 517, "mean_dose": 1.064, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.15}}
CLAUDE: Drift now looks right (shift 0). The pattern is overexposed: area ratio is 1.25 and there are 390 extra pixels. Recalibrating with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.76, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.943}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1550, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 521, "mean_dose": 0.943, "believed": {"dx": 3, "dy": 2, "gain": 0.76, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief. It was badly underexposed (area ratio 0.55, IoU 0.54) and the drift was wrong. Calibration found drift (3, 2) px, gain 0.63 and core 1.15 nm. After the replan the drift was corrected (shift 0), but the pattern was overexposed (area ratio 1.25, 390 extra px, IoU 0.79). The fitted gain was too low and the blur too narrow. Recalibrating on both exposures gave gain 0.76 and core 1.5 nm. The replan with those values matched the target exactly: IoU 1.0 on exposure 3, with no missed or extra pixels. I stopped there and did not use the remaining exposures."})
  -> {"ok": true}

IoU per exposure: [0.5446, 0.7948, 1.0]
Diagnosis: The first exposure was planned at the nominal belief. It was badly underexposed (area ratio 0.55, IoU 0.54) and the drift was wrong. Calibration found drift (3, 2) px, gain 0.63 and core 1.15 nm. After the replan the drift was corrected (shift 0), but the pattern was overexposed (area ratio 1.25, 390 extra px, IoU 0.79). The fitted gain was too low and the blur too narrow. Recalibrating on both exposures gave gain 0.76 and core 1.5 nm. The replan with those values matched the target exactly: IoU 1.0 on exposure 3, with no missed or extra pixels. I stopped there and did not use the remaining exposures.