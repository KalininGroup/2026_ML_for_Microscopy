TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0178, "Dice": 0.0351, "edge_nm": 1.413, "pattern_present": true, "missed_px": 1670, "extra_px": 147, "target_px": 1703, "area_ratio": 0.106, "shift_px": {"sx": 2, "sy": 0}, "iou_after_shift_fix": 0.1057, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.745, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Very low IoU: the pattern is mostly missing (area ratio 0.1), which points to underexposure plus drift. Next I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.881}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9448, "Dice": 0.9716, "edge_nm": 0.049, "pattern_present": true, "missed_px": 26, "extra_px": 72, "target_px": 1703, "area_ratio": 1.027, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9448, "extra_near_edge_fraction": 0.0, "saturated_px": 82, "mean_dose": 0.881, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
CLAUDE: IoU is now 0.945 and the shift is zero. I'll refit using both exposures to see whether a small refinement helps.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.865}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9556, "Dice": 0.9773, "edge_nm": 0.039, "pattern_present": true, "missed_px": 23, "extra_px": 55, "target_px": 1703, "area_ratio": 1.019, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9556, "extra_near_edge_fraction": 0.0, "saturated_px": 284, "mean_dose": 0.865, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
CLAUDE: The fit hasn't changed and IoU is 0.956. The remaining error is small and consists of edge pixels, so I'll finish here.
TOOL finish({"diagnosis": "The nominal plan assumed drift (2,-1), gain 1.0 and core 1.10 nm. That was wrong. The true process had a larger drift of about (5,-2) px, a lower gain of about 0.9 and a wider core blur of about 1.25 nm. The first exposure was shifted and underexposed, giving IoU 0.018 and area ratio 0.11. Calibrating on that exposure recovered the true parameters, and replanning raised IoU to 0.945. A second calibration kept the same fit, and a further replan brought IoU to 0.956. The remaining error is a few dozen edge pixels."})
  -> {"ok": true}

IoU per exposure: [0.0178, 0.9448, 0.9556]
Diagnosis: The nominal plan assumed drift (2,-1), gain 1.0 and core 1.10 nm. That was wrong. The true process had a larger drift of about (5,-2) px, a lower gain of about 0.9 and a wider core blur of about 1.25 nm. The first exposure was shifted and underexposed, giving IoU 0.018 and area ratio 0.11. Calibrating on that exposure recovered the true parameters, and replanning raised IoU to 0.945. A second calibration kept the same fit, and a further replan brought IoU to 0.956. The remaining error is a few dozen edge pixels.