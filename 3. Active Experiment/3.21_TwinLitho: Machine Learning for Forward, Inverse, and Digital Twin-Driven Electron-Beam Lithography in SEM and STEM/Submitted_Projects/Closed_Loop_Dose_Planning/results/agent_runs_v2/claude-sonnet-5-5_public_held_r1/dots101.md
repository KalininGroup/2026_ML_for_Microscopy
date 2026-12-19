TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3173, "Dice": 0.4818, "edge_nm": 1.421, "pattern_present": true, "missed_px": 273, "extra_px": 54, "target_px": 425, "area_ratio": 0.485, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.4847, "extra_near_edge_fraction": 0.0, "saturated_px": 5, "mean_dose": 0.325, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure plus a drift mismatch. Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.479}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.979, "Dice": 0.9894, "edge_nm": 0.01, "pattern_present": true, "missed_px": 5, "extra_px": 4, "target_px": 425, "area_ratio": 0.998, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.979, "extra_near_edge_fraction": 0.0, "saturated_px": 128, "mean_dose": 0.479, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL finish({"diagnosis": "The first exposure used the nominal belief. It showed two errors: a drift mismatch (the true drift was about dx=4, dy=0 px, not 2, -1) and underexposure (fitted gain about 0.87, with core blur about 1.35 nm instead of 1.10). That exposure gave IoU 0.32 and area ratio 0.485. I calibrated the twin to those values and replanned for 80 steps. The next exposure reached IoU 0.979, with zero shift and area ratio 0.998. A second calibration returned the same fit, so I stopped there. The last exposure's score is 0.979."})
  -> {"ok": true}

IoU per exposure: [0.3173, 0.979]
Diagnosis: The first exposure used the nominal belief. It showed two errors: a drift mismatch (the true drift was about dx=4, dy=0 px, not 2, -1) and underexposure (fitted gain about 0.87, with core blur about 1.35 nm instead of 1.10). That exposure gave IoU 0.32 and area ratio 0.485. I calibrated the twin to those values and replanned for 80 steps. The next exposure reached IoU 0.979, with zero shift and area ratio 0.998. A second calibration returned the same fit, so I stopped there. The last exposure's score is 0.979.