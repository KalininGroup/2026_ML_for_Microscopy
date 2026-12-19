TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 91, "extra_px": 0, "target_px": 91, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 46, "mean_dose": 0.136, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower gain and widen core per instructions.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.265})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.265}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.153}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0, "Dice": 0.0, "edge_nm": 2.082, "pattern_present": true, "missed_px": 91, "extra_px": 10, "target_px": 91, "area_ratio": 0.11, "shift_px": {"sx": -3, "sy": 2}, "iou_after_shift_fix": 0.1099, "extra_near_edge_fraction": 0.0, "saturated_px": 121, "mean_dose": 0.153, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.265}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.87, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.183}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9341, "Dice": 0.9659, "edge_nm": 0.041, "pattern_present": true, "missed_px": 6, "extra_px": 0, "target_px": 91, "area_ratio": 0.934, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9341, "extra_near_edge_fraction": 0.0, "saturated_px": 2, "mean_dose": 0.183, "believed": {"dx": -1, "dy": 2, "gain": 0.87, "core_nm": 1.5}}
CLAUDE: Good: IoU 0.934, no drift error remaining, slight underexposure (6 missed px). Calibrate again and replan.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.174}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 91, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 103, "mean_dose": 0.174, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The first two exposures developed nothing or almost nothing. The nominal belief was wrong: the real drift was about (-1, +2) px, not (+2, -1). The process was also underexposed and blurrier than assumed. Calibration after the first pattern appeared gave drift (-1, 2), gain about 0.87 and core about 1.5 nm, and that raised IoU to 0.934. A second calibration refined the fit to gain 0.82 and core 1.45 nm. After a replan, IoU reached 1.0, with no missed or extra pixels, on exposure 4 of 6."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0, 0.9341, 1.0]
Diagnosis: The first two exposures developed nothing or almost nothing. The nominal belief was wrong: the real drift was about (-1, +2) px, not (+2, -1). The process was also underexposed and blurrier than assumed. Calibration after the first pattern appeared gave drift (-1, 2), gain about 0.87 and core about 1.5 nm, and that raised IoU to 0.934. A second calibration refined the fit to gain 0.82 and core 1.45 nm. After a replan, IoU reached 1.0, with no missed or extra pixels, on exposure 4 of 6.