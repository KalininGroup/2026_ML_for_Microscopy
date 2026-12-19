TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3898, "Dice": 0.5609, "edge_nm": 1.373, "pattern_present": true, "missed_px": 985, "extra_px": 925, "target_px": 2205, "area_ratio": 0.973, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.9728, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.856, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift (the pattern is shifted about 3 px in x, versus the believed 2). I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.15}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.952}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 2205, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 121, "mean_dose": 0.952, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.15}}
TOOL finish({"diagnosis": "The first exposure had two errors. The true drift was larger than the nominal belief (about dx=5, dy=-2 px, against 2 and -1). The gain was also lower, about 0.86, so the dose was underexposed. The first exposure gave IoU 0.39. Calibrating on that one exposure fitted drift (5,-2), gain 0.86 and core blur 1.15 nm. After a replan with 80 steps, the second exposure gave IoU 1.0, with 0 missed and 0 extra pixels. I stopped there and did not use the remaining exposures."})
  -> {"ok": true}

IoU per exposure: [0.3898, 1.0]
Diagnosis: The first exposure had two errors. The true drift was larger than the nominal belief (about dx=5, dy=-2 px, against 2 and -1). The gain was also lower, about 0.86, so the dose was underexposed. The first exposure gave IoU 0.39. Calibrating on that one exposure fitted drift (5,-2), gain 0.86 and core blur 1.15 nm. After a replan with 80 steps, the second exposure gave IoU 1.0, with 0 missed and 0 extra pixels. I stopped there and did not use the remaining exposures.