TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0395, "Dice": 0.0761, "edge_nm": 5.76, "pattern_present": true, "missed_px": 1246, "extra_px": 114, "target_px": 1302, "area_ratio": 0.131, "shift_px": {"sx": -2, "sy": 1}, "iou_after_shift_fix": 0.1306, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.536, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Very low IoU: the pattern is mostly missing (area ratio 0.13) and shifted. The error looks like drift plus underexposure. Calibrating next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -1, "dy": 2, "gain": 0.7, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.834}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6896, "Dice": 0.8163, "edge_nm": 0.456, "pattern_present": true, "missed_px": 0, "extra_px": 586, "target_px": 1302, "area_ratio": 1.45, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6896, "extra_near_edge_fraction": 0.0, "saturated_px": 3, "mean_dose": 0.834, "believed": {"dx": -1, "dy": 2, "gain": 0.7, "core_nm": 1.2}}
CLAUDE: Drift is fixed, but the pattern is now overexposed (area ratio 1.45). I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.734}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1302, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 30, "mean_dose": 0.734, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief. It had two errors: a drift of about (-1, +2) px instead of (+2, -1), and a gain that was too low (about 0.7 to 0.8), so the pattern was underexposed and only 13% of the area developed. Calibration after exposure 1 corrected the drift and gain. That gave IoU 0.69, but the pattern was overexposed (area ratio 1.45) because the gain and blur estimates were still rough. Recalibrating on both exposures gave gain 0.82 and core blur 1.45 nm. After a replan, exposure 3 reached IoU 1.0 with no missed or extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0395, 0.6896, 1.0]
Diagnosis: The first exposure was planned at the nominal belief. It had two errors: a drift of about (-1, +2) px instead of (+2, -1), and a gain that was too low (about 0.7 to 0.8), so the pattern was underexposed and only 13% of the area developed. Calibration after exposure 1 corrected the drift and gain. That gave IoU 0.69, but the pattern was overexposed (area ratio 1.45) because the gain and blur estimates were still rough. Recalibrating on both exposures gave gain 0.82 and core blur 1.45 nm. After a replan, exposure 3 reached IoU 1.0 with no missed or extra pixels.