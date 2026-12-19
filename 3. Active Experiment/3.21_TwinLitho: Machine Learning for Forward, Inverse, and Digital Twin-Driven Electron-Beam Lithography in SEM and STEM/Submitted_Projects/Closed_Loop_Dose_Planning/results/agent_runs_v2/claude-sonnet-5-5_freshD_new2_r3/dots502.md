TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0741, "Dice": 0.1379, "edge_nm": 2.411, "pattern_present": true, "missed_px": 577, "extra_px": 23, "target_px": 625, "area_ratio": 0.114, "shift_px": {"sx": 1, "sy": 1}, "iou_after_shift_fix": 0.1136, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.409, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a small developed area (area_ratio 0.114): this looks like underexposure plus drift. I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.3}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.829}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6565, "Dice": 0.7926, "edge_nm": 0.36, "pattern_present": true, "missed_px": 0, "extra_px": 327, "target_px": 625, "area_ratio": 1.523, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6565, "extra_near_edge_fraction": 0.0, "saturated_px": 219, "mean_dose": 0.829, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.3}}
CLAUDE: Drift is now corrected (shift 0). The pattern is overexposed: 327 extra pixels and area ratio 1.52. I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.73}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9777, "Dice": 0.9887, "edge_nm": 0.012, "pattern_present": true, "missed_px": 11, "extra_px": 3, "target_px": 625, "area_ratio": 0.987, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9777, "extra_near_edge_fraction": 0.0, "saturated_px": 279, "mean_dose": 0.73, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief and came out badly underexposed (area ratio 0.11, IoU 0.074) with a drift error. Calibration put drift at about (3, 2) px, gain at 0.63 and core blur at 1.3 nm. After replanning, the drift was corrected (shift 0) but the pattern was overexposed (area ratio 1.52, IoU 0.66). That is a gain and blur mismatch. Recalibrating on both exposures gave gain 0.78 and core 1.55 nm. The replan with those values reached IoU 0.978 (11 missed px, 3 extra px). A fourth calibration returned the same belief, so I stopped there. The remaining error is small."})
  -> {"ok": true}

IoU per exposure: [0.0741, 0.6565, 0.9777]
Diagnosis: The first exposure was planned at the nominal belief and came out badly underexposed (area ratio 0.11, IoU 0.074) with a drift error. Calibration put drift at about (3, 2) px, gain at 0.63 and core blur at 1.3 nm. After replanning, the drift was corrected (shift 0) but the pattern was overexposed (area ratio 1.52, IoU 0.66). That is a gain and blur mismatch. Recalibrating on both exposures gave gain 0.78 and core 1.55 nm. The replan with those values reached IoU 0.978 (11 missed px, 3 extra px). A fourth calibration returned the same belief, so I stopped there. The remaining error is small.