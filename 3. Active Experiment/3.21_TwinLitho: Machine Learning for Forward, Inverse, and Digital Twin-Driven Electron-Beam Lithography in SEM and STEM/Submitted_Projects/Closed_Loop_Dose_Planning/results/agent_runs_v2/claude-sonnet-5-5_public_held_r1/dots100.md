TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 364, "extra_px": 0, "target_px": 364, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 34, "mean_dose": 0.299, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower gain and widen the core, as instructed.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.265})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.265}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.433}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.2233, "Dice": 0.3651, "edge_nm": 0.627, "pattern_present": true, "missed_px": 230, "extra_px": 236, "target_px": 364, "area_ratio": 1.016, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.9838, "extra_near_edge_fraction": 0.0, "saturated_px": 365, "mean_dose": 0.433, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.265}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 4, "dy": 0, "gain": 0.78, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.434}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9973, "Dice": 0.9986, "edge_nm": 0.002, "pattern_present": true, "missed_px": 0, "extra_px": 1, "target_px": 364, "area_ratio": 1.003, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9973, "extra_near_edge_fraction": 0.0, "saturated_px": 120, "mean_dose": 0.434, "believed": {"dx": 4, "dy": 0, "gain": 0.78, "core_nm": 1.2}}
TOOL finish({"diagnosis": "The first exposure was planned at nominal belief and was badly underexposed, so nothing developed. I lowered the believed gain and widened the core blur, then replanned. That exposure developed a pattern that was offset from the target (shift of about 2 px in x and 1 px in y). Calibration fitted drift dx=4, dy=0, gain 0.78 and core 1.2 nm, with no unexplained pixels. After replanning with the fitted belief, IoU was 0.997 with 1 extra pixel and no missed pixels. The causes were an unmodelled drift (larger than nominal) and overestimated gain (underexposure). Calibrating the twin on the developed pattern fixed both."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.2233, 0.9973]
Diagnosis: The first exposure was planned at nominal belief and was badly underexposed, so nothing developed. I lowered the believed gain and widened the core blur, then replanned. That exposure developed a pattern that was offset from the target (shift of about 2 px in x and 1 px in y). Calibration fitted drift dx=4, dy=0, gain 0.78 and core 1.2 nm, with no unexplained pixels. After replanning with the fitted belief, IoU was 0.997 with 1 extra pixel and no missed pixels. The causes were an unmodelled drift (larger than nominal) and overestimated gain (underexposure). Calibrating the twin on the developed pattern fixed both.