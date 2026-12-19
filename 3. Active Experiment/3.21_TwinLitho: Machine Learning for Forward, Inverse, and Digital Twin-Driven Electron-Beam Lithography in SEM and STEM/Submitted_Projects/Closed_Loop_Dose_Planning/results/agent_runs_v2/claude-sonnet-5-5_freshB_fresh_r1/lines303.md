TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4733, "Dice": 0.6425, "edge_nm": 0.97, "pattern_present": true, "missed_px": 1019, "extra_px": 301, "target_px": 2205, "area_ratio": 0.674, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.6744, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.856, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift mismatch plus underexposure (area ratio 0.67). Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.76, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.097}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.987, "Dice": 0.9935, "edge_nm": 0.021, "pattern_present": true, "missed_px": 0, "extra_px": 29, "target_px": 2205, "area_ratio": 1.013, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.987, "extra_near_edge_fraction": 0.0, "saturated_px": 478, "mean_dose": 1.097, "believed": {"dx": 0, "dy": 1, "gain": 0.76, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The first exposure had two errors. The process drift was different from the nominal belief, and there was underexposure: the fit gave gain of about 0.76 and a wider core blur of about 1.4 nm. Calibration moved the belief to dx=0, dy=1, gain 0.76 and core 1.4 nm. After replanning with that belief, IoU went from 0.47 to 0.987. Shift was 0, area ratio was 1.013, and 29 extra pixels remained. I stopped there so the last exposure would not be a speculative change."})
  -> {"ok": true}

IoU per exposure: [0.4733, 0.987]
Diagnosis: The first exposure had two errors. The process drift was different from the nominal belief, and there was underexposure: the fit gave gain of about 0.76 and a wider core blur of about 1.4 nm. Calibration moved the belief to dx=0, dy=1, gain 0.76 and core 1.4 nm. After replanning with that belief, IoU went from 0.47 to 0.987. Shift was 0, area ratio was 1.013, and 29 extra pixels remained. I stopped there so the last exposure would not be a speculative change.