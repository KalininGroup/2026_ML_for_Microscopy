TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.1423, "Dice": 0.2492, "edge_nm": 0.891, "pattern_present": true, "missed_px": 848, "extra_px": 56, "target_px": 998, "area_ratio": 0.206, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.2064, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.506, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with only 20% of the target area developed. That points to underexposure, plus a drift that differs from the belief. I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.776}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.989, "Dice": 0.9945, "edge_nm": 0.008, "pattern_present": true, "missed_px": 10, "extra_px": 1, "target_px": 998, "area_ratio": 0.991, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.989, "extra_near_edge_fraction": 0.0, "saturated_px": 253, "mean_dose": 0.776, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief, and the real process differed from it. It had a drift mismatch and was underexposed: gain was about 0.8, and the core blur was wider than assumed. Only 20% of the target area developed, so IoU was 0.14. Calibration fitted drift (dx=0, dy=1 px), gain 0.8 and core blur 1.5 nm, with 0 unexplained pixels. After a replan at 80 steps, IoU rose to 0.989, with 10 missed pixels and 1 extra. I stopped there, because the remaining error is tiny and another change would be speculative."})
  -> {"ok": true}

IoU per exposure: [0.1423, 0.989]
Diagnosis: The first exposure was planned at the nominal belief, and the real process differed from it. It had a drift mismatch and was underexposed: gain was about 0.8, and the core blur was wider than assumed. Only 20% of the target area developed, so IoU was 0.14. Calibration fitted drift (dx=0, dy=1 px), gain 0.8 and core blur 1.5 nm, with 0 unexplained pixels. After a replan at 80 steps, IoU rose to 0.989, with 10 missed pixels and 1 extra. I stopped there, because the remaining error is tiny and another change would be speculative.