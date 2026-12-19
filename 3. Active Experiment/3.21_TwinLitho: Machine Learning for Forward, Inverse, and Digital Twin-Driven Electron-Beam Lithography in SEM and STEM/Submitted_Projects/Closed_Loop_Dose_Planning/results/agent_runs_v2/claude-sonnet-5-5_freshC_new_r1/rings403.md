TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 848, "extra_px": 0, "target_px": 848, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.425, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed, which points to underexposure. Calibration has nothing to fit yet, so I'll lower the believed gain and widen the core blur.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.553}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.1286, "Dice": 0.2278, "edge_nm": 0.991, "pattern_present": true, "missed_px": 645, "extra_px": 731, "target_px": 848, "area_ratio": 1.101, "shift_px": {"sx": -5, "sy": -1}, "iou_after_shift_fix": 0.9059, "extra_near_edge_fraction": 0.0, "saturated_px": 468, "mean_dose": 0.553, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed this time, and it's shifted by about -5 px in x. That looks like drift error. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.561}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9872, "Dice": 0.9935, "edge_nm": 0.01, "pattern_present": true, "missed_px": 1, "extra_px": 10, "target_px": 848, "area_ratio": 1.011, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9872, "extra_near_edge_fraction": 0.0, "saturated_px": 91, "mean_dose": 0.561, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
CLAUDE: IoU is 0.987, which is near the ceiling, so I'll stop here.
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, was underexposed and nothing developed. After I lowered the believed gain and widened the blur, a pattern developed but sat about 5 px off in x, so the dominant error was drift. The calibration fit drift (-3, -2) px, gain 0.85 and core blur 1.4 nm. After replanning with that belief, IoU rose to 0.987 with zero residual shift. The IoU of the last exposure is 0.987."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.1286, 0.9872]
Diagnosis: The first exposure, planned at the nominal belief, was underexposed and nothing developed. After I lowered the believed gain and widened the blur, a pattern developed but sat about 5 px off in x, so the dominant error was drift. The calibration fit drift (-3, -2) px, gain 0.85 and core blur 1.4 nm. After replanning with that belief, IoU rose to 0.987 with zero residual shift. The IoU of the last exposure is 0.987.