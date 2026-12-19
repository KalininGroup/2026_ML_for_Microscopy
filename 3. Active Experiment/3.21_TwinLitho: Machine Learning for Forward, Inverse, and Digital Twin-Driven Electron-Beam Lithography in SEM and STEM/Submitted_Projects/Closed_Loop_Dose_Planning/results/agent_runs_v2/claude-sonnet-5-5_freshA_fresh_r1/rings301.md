TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0825, "Dice": 0.1524, "edge_nm": 0.821, "pattern_present": true, "missed_px": 863, "extra_px": 183, "target_px": 957, "area_ratio": 0.289, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.2894, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.448, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU: the pattern is shifted and underexposed. Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.517}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9876, "Dice": 0.9937, "edge_nm": 0.012, "pattern_present": true, "missed_px": 5, "extra_px": 7, "target_px": 957, "area_ratio": 1.002, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9876, "extra_near_edge_fraction": 0.0, "saturated_px": 65, "mean_dose": 0.517, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief. The real process had more drift than assumed (about dx=5, dy=-2 px instead of 2, -1), and its gain was lower and its blur wider (about 0.9 and 1.25 nm). That left the pattern shifted and underexposed, with IoU 0.08. One calibration fit all of these values. After a replan with 80 steps, IoU rose to 0.988, with area ratio 1.00 and no residual shift. I stopped there and did not spend the remaining exposures."})
  -> {"ok": true}

IoU per exposure: [0.0825, 0.9876]
Diagnosis: The first exposure used the nominal belief. The real process had more drift than assumed (about dx=5, dy=-2 px instead of 2, -1), and its gain was lower and its blur wider (about 0.9 and 1.25 nm). That left the pattern shifted and underexposed, with IoU 0.08. One calibration fit all of these values. After a replan with 80 steps, IoU rose to 0.988, with area ratio 1.00 and no residual shift. I stopped there and did not spend the remaining exposures.