TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 731, "extra_px": 0, "target_px": 731, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.407, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower gain and widen the core, as instructed.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.529}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0938, "Dice": 0.1715, "edge_nm": 1.018, "pattern_present": true, "missed_px": 627, "extra_px": 378, "target_px": 731, "area_ratio": 0.659, "shift_px": {"sx": -3, "sy": 3}, "iou_after_shift_fix": 0.6503, "extra_near_edge_fraction": 0.0, "saturated_px": 474, "mean_dose": 0.529, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed, but it's shifted. That points to drift error. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.575}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9408, "Dice": 0.9695, "edge_nm": 0.05, "pattern_present": true, "missed_px": 0, "extra_px": 46, "target_px": 731, "area_ratio": 1.063, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9408, "extra_near_edge_fraction": 0.0, "saturated_px": 122, "mean_dose": 0.575, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.564}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9556, "Dice": 0.9773, "edge_nm": 0.037, "pattern_present": true, "missed_px": 0, "extra_px": 34, "target_px": 731, "area_ratio": 1.047, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9556, "extra_near_edge_fraction": 0.0, "saturated_px": 282, "mean_dose": 0.564, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The first exposure was planned at nominal belief and developed nothing, so the dose was underexposed. I lowered the believed gain and widened the core blur. The second exposure developed a pattern, but it was shifted by about (-3, +3) px. Calibration then found the true drift was about dx=-1, dy=2 px (the nominal belief was dx=2, dy=-1), gain about 0.82 and core blur about 1.45 nm. Replanning with that belief gave IoU 0.94 with zero shift. One more replan at the same belief raised IoU to 0.956 with no missed pixels and 34 extra pixels. The remaining error is a slight overexposure of the pattern."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0938, 0.9408, 0.9556]
Diagnosis: The first exposure was planned at nominal belief and developed nothing, so the dose was underexposed. I lowered the believed gain and widened the core blur. The second exposure developed a pattern, but it was shifted by about (-3, +3) px. Calibration then found the true drift was about dx=-1, dy=2 px (the nominal belief was dx=2, dy=-1), gain about 0.82 and core blur about 1.45 nm. Replanning with that belief gave IoU 0.94 with zero shift. One more replan at the same belief raised IoU to 0.956 with no missed pixels and 34 extra pixels. The remaining error is a slight overexposure of the pattern.