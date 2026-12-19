TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2713, "Dice": 0.4268, "edge_nm": 1.969, "pattern_present": true, "missed_px": 448, "extra_px": 186, "target_px": 684, "area_ratio": 0.617, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.617, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.445, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure plus drift error (shift is 3 px in x, not 2). Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.571}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9971, "Dice": 0.9985, "edge_nm": 0.002, "pattern_present": true, "missed_px": 1, "extra_px": 1, "target_px": 684, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9971, "extra_near_edge_fraction": 0.0, "saturated_px": 159, "mean_dose": 0.571, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. The drift was larger than assumed: the measured shift was 3 px in x, and calibration put the true drift at about dx=5, dy=-2. The pattern was also underexposed, with area ratio 0.62 and IoU 0.27. Calibration gave gain 0.9 and core blur 1.25 nm. After I replanned with that belief, the second exposure reached IoU 0.997, with 1 missed pixel and 1 extra pixel. I stopped there and did not spend more exposures on a change that could make it worse."})
  -> {"ok": true}

IoU per exposure: [0.2713, 0.9971]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. The drift was larger than assumed: the measured shift was 3 px in x, and calibration put the true drift at about dx=5, dy=-2. The pattern was also underexposed, with area ratio 0.62 and IoU 0.27. Calibration gave gain 0.9 and core blur 1.25 nm. After I replanned with that belief, the second exposure reached IoU 0.997, with 1 missed pixel and 1 extra pixel. I stopped there and did not spend more exposures on a change that could make it worse.