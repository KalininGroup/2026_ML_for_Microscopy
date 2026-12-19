TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": 2.544, "pattern_present": true, "missed_px": 882, "extra_px": 356, "target_px": 882, "area_ratio": 0.404, "shift_px": {"sx": -4, "sy": 0}, "iou_after_shift_fix": 0.4036, "extra_near_edge_fraction": 0.0, "saturated_px": 3, "mean_dose": 0.379, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Something developed, but IoU is 0 and the pattern is shifted by about -4 px in x. This looks like drift plus underexposure. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.491}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9989, "Dice": 0.9994, "edge_nm": 0.001, "pattern_present": true, "missed_px": 1, "extra_px": 0, "target_px": 882, "area_ratio": 0.999, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9989, "extra_near_edge_fraction": 0.0, "saturated_px": 2, "mean_dose": 0.491, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief. That belief was wrong in three ways: drift (the pattern was shifted about 4 px in x), underexposure (gain was lower than assumed) and blur mismatch. IoU was 0 and area_ratio was 0.40. Calibration fit drift dx=-3, dy=-2, gain 0.85 and core 1.4 nm. I replanned with 80 steps on that fit. The second exposure gave IoU 0.9989, with 1 missed pixel and no extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.9989]
Diagnosis: The first exposure was planned at the nominal belief. That belief was wrong in three ways: drift (the pattern was shifted about 4 px in x), underexposure (gain was lower than assumed) and blur mismatch. IoU was 0 and area_ratio was 0.40. Calibration fit drift dx=-3, dy=-2, gain 0.85 and core 1.4 nm. I replanned with 80 steps on that fit. The second exposure gave IoU 0.9989, with 1 missed pixel and no extra pixels.