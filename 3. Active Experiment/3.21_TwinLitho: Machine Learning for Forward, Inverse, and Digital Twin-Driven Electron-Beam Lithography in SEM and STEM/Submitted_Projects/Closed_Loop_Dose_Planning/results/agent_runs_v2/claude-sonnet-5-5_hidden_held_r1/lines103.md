TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 558, "extra_px": 0, "target_px": 558, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 12, "mean_dose": 0.303, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower the believed gain and widen the core, as instructed.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.377}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0, "Dice": 0.0, "edge_nm": 1.041, "pattern_present": true, "missed_px": 558, "extra_px": 528, "target_px": 558, "area_ratio": 0.946, "shift_px": {"sx": -3, "sy": 2}, "iou_after_shift_fix": 0.9462, "extra_near_edge_fraction": 0.0, "saturated_px": 228, "mean_dose": 0.377, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed, but it's shifted by (-3, 2) px. That's a drift error. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.79, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.464}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 558, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.464, "believed": {"dx": -1, "dy": 2, "gain": 0.79, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The first exposure was underexposed because the true gain was lower than nominal, so nothing developed. After I lowered the believed gain and widened the core blur, a pattern developed but sat about (-3, +2) px from the target. That was a drift error: the true drift was near dx=-1, dy=2, not the nominal dx=2, dy=-1. Calibration fitted drift (-1, 2), gain 0.79 and core 1.4 nm. After a replan with those values, exposure 3 gave IoU 1.0 with no missed or extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0, 1.0]
Diagnosis: The first exposure was underexposed because the true gain was lower than nominal, so nothing developed. After I lowered the believed gain and widened the core blur, a pattern developed but sat about (-3, +2) px from the target. That was a drift error: the true drift was near dx=-1, dy=2, not the nominal dx=2, dy=-1. Calibration fitted drift (-1, 2), gain 0.79 and core 1.4 nm. After a replan with those values, exposure 3 gave IoU 1.0 with no missed or extra pixels.