TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0644, "Dice": 0.121, "edge_nm": 1.217, "pattern_present": true, "missed_px": 897, "extra_px": 236, "target_px": 975, "area_ratio": 0.322, "shift_px": {"sx": -2, "sy": 2}, "iou_after_shift_fix": 0.3221, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.503, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift mismatch (the pattern is shifted by about (-2, +2) px) and underexposure (area ratio 0.32). Calibrating next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.745}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9898, "Dice": 0.9949, "edge_nm": 0.006, "pattern_present": true, "missed_px": 9, "extra_px": 1, "target_px": 975, "area_ratio": 0.992, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9898, "extra_near_edge_fraction": 0.0, "saturated_px": 118, "mean_dose": 0.745, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief. It had two errors: a drift mismatch (the true drift was about dx=-1, dy=2 px, not 2, -1) and underexposure (fitted gain about 0.82, with core blur about 1.45 nm). That gave IoU 0.064 and area ratio 0.32. I calibrated the twin on that exposure and replanned the dose with the fitted values. The second exposure reached IoU 0.99 with zero shift and area ratio 0.992. I stopped there, so I didn't spend the remaining exposures on speculative changes."})
  -> {"ok": true}

IoU per exposure: [0.0644, 0.9898]
Diagnosis: The first exposure used the nominal belief. It had two errors: a drift mismatch (the true drift was about dx=-1, dy=2 px, not 2, -1) and underexposure (fitted gain about 0.82, with core blur about 1.45 nm). That gave IoU 0.064 and area ratio 0.32. I calibrated the twin on that exposure and replanned the dose with the fitted values. The second exposure reached IoU 0.99 with zero shift and area ratio 0.992. I stopped there, so I didn't spend the remaining exposures on speculative changes.