TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 524, "extra_px": 0, "target_px": 524, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.34, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Per the workflow, I'll lower the believed gain and widen the core blur, then replan.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.501}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.11, "Dice": 0.1981, "edge_nm": 0.785, "pattern_present": true, "missed_px": 450, "extra_px": 149, "target_px": 524, "area_ratio": 0.426, "shift_px": {"sx": -2, "sy": 1}, "iou_after_shift_fix": 0.4256, "extra_near_edge_fraction": 0.0, "saturated_px": 519, "mean_dose": 0.501, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 0, "dy": 1, "gain": 0.62, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.65}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.7892, "Dice": 0.8822, "edge_nm": 0.122, "pattern_present": true, "missed_px": 0, "extra_px": 140, "target_px": 524, "area_ratio": 1.267, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7892, "extra_near_edge_fraction": 0.0, "saturated_px": 247, "mean_dose": 0.65, "believed": {"dx": 0, "dy": 1, "gain": 0.62, "core_nm": 1.2}}
CLAUDE: Drift is now corrected, but the pattern is overexposed (area ratio 1.27). I'll recalibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.573}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9981, "Dice": 0.999, "edge_nm": 0.002, "pattern_present": true, "missed_px": 0, "extra_px": 1, "target_px": 524, "area_ratio": 1.002, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9981, "extra_near_edge_fraction": 0.0, "saturated_px": 412, "mean_dose": 0.573, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure was underexposed and developed nothing, because the nominal gain was too high and the drift was wrong. I lowered the believed gain and widened the blur, and that exposure developed a pattern. Calibration then found the real drift (dx=0, dy=1 instead of 2, -1). A second calibration, after the drift fix left the pattern overexposed (area ratio 1.27), gave gain 0.8 and core blur 1.5 nm. After replanning with those values, IoU reached 0.998 with 1 extra pixel and 0 missed. I stopped at exposure 4 of 6."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.11, 0.7892, 0.9981]
Diagnosis: The first exposure was underexposed and developed nothing, because the nominal gain was too high and the drift was wrong. I lowered the believed gain and widened the blur, and that exposure developed a pattern. Calibration then found the real drift (dx=0, dy=1 instead of 2, -1). A second calibration, after the drift fix left the pattern overexposed (area ratio 1.27), gave gain 0.8 and core blur 1.5 nm. After replanning with those values, IoU reached 0.998 with 1 extra pixel and 0 missed. I stopped at exposure 4 of 6.