TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0687, "Dice": 0.1286, "edge_nm": 1.478, "pattern_present": true, "missed_px": 1750, "extra_px": 161, "target_px": 1891, "area_ratio": 0.16, "shift_px": {"sx": -3, "sy": 3}, "iou_after_shift_fix": 0.1597, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.737, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a shift and low area ratio: drift plus underexposure. Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.063}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9148, "Dice": 0.9555, "edge_nm": 0.158, "pattern_present": true, "missed_px": 23, "extra_px": 151, "target_px": 1891, "area_ratio": 1.068, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9148, "extra_near_edge_fraction": 0.0, "saturated_px": 286, "mean_dose": 1.063, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
CLAUDE: Good, IoU 0.915. Recalibrate with both exposures and replan.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.075}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9141, "Dice": 0.9551, "edge_nm": 0.162, "pattern_present": true, "missed_px": 18, "extra_px": 158, "target_px": 1891, "area_ratio": 1.074, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9141, "extra_near_edge_fraction": 0.0, "saturated_px": 918, "mean_dose": 1.075, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL update_twin_belief({"core_nm": 1.25})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.8200000000000002, "core_nm": 1.25}}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.004}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.8012, "Dice": 0.8896, "edge_nm": 0.322, "pattern_present": true, "missed_px": 166, "extra_px": 262, "target_px": 1891, "area_ratio": 1.051, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8012, "extra_near_edge_fraction": 0.0, "saturated_px": 721, "mean_dose": 1.004, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.25}}
CLAUDE: Worse. Recalibrate with all the data.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 4, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.056}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9141, "Dice": 0.9551, "edge_nm": 0.161, "pattern_present": true, "missed_px": 19, "extra_px": 157, "target_px": 1891, "area_ratio": 1.073, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9141, "extra_near_edge_fraction": 0.0, "saturated_px": 1225, "mean_dose": 1.056, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
CLAUDE: Plateaued at 0.914; I'll finish here.
TOOL finish({"diagnosis": "The first exposure, planned at nominal belief, gave IoU 0.07. The true process had a drift of about (-1, +2) px instead of (+2, -1). It also had lower gain (about 0.82, which means underexposure) and wider core blur (about 1.45 nm). Calibrating the twin to those values and replanning raised IoU to about 0.915. A manual test with core blur 1.25 nm made it worse (0.80). The calibrated fit was therefore right, and I restored it. The result plateaued at about 0.914, with about 150 extra pixels left. The last exposure scored IoU 0.914."})
  -> {"ok": true}

IoU per exposure: [0.0687, 0.9148, 0.9141, 0.8012, 0.9141]
Diagnosis: The first exposure, planned at nominal belief, gave IoU 0.07. The true process had a drift of about (-1, +2) px instead of (+2, -1). It also had lower gain (about 0.82, which means underexposure) and wider core blur (about 1.45 nm). Calibrating the twin to those values and replanning raised IoU to about 0.915. A manual test with core blur 1.25 nm made it worse (0.80). The calibrated fit was therefore right, and I restored it. The result plateaued at about 0.914, with about 150 extra pixels left. The last exposure scored IoU 0.914.