TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4311, "Dice": 0.6025, "edge_nm": 1.698, "pattern_present": true, "missed_px": 951, "extra_px": 3, "target_px": 1674, "area_ratio": 0.434, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.4337, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.668, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure: only 43% of the target area developed, with few extra pixels. I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.76, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.952}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9946, "Dice": 0.9973, "edge_nm": 0.003, "pattern_present": true, "missed_px": 9, "extra_px": 0, "target_px": 1674, "area_ratio": 0.995, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9946, "extra_near_edge_fraction": 0.0, "saturated_px": 420, "mean_dose": 0.952, "believed": {"dx": 3, "dy": 2, "gain": 0.76, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, was badly underexposed. IoU was 0.43 and area ratio 0.43. The true process had different drift (fit: dx=3, dy=2 px), lower gain (about 0.76) and a wider core blur (about 1.5 nm) than nominal. I calibrated the twin to the first pattern and replanned for 80 steps with the fitted belief. The next exposure reached IoU 0.9946, with no shift, 9 missed pixels and 0 extra pixels. I stopped there because the remaining error was small and another change could make the score worse."})
  -> {"ok": true}

IoU per exposure: [0.4311, 0.9946]
Diagnosis: The first exposure, planned at the nominal belief, was badly underexposed. IoU was 0.43 and area ratio 0.43. The true process had different drift (fit: dx=3, dy=2 px), lower gain (about 0.76) and a wider core blur (about 1.5 nm) than nominal. I calibrated the twin to the first pattern and replanned for 80 steps with the fitted belief. The next exposure reached IoU 0.9946, with no shift, 9 missed pixels and 0 extra pixels. I stopped there because the remaining error was small and another change could make the score worse.