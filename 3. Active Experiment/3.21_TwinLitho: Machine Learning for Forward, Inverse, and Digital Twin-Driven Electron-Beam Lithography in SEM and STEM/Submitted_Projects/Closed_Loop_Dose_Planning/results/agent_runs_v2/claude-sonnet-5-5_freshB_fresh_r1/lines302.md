TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.487, "Dice": 0.655, "edge_nm": 1.794, "pattern_present": true, "missed_px": 880, "extra_px": 184, "target_px": 1890, "area_ratio": 0.632, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.6317, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.749, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure plus a drift error. Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.75, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.091}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9921, "Dice": 0.996, "edge_nm": 0.008, "pattern_present": true, "missed_px": 8, "extra_px": 7, "target_px": 1890, "area_ratio": 0.999, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9921, "extra_near_edge_fraction": 0.0, "saturated_px": 450, "mean_dose": 1.091, "believed": {"dx": 0, "dy": 1, "gain": 0.75, "core_nm": 1.35}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. The drift was wrong: the true drift was about dx=0, dy=+1 px, not dx=2, dy=-1. The pattern was also underexposed: the fitted gain was about 0.75, and the fitted core blur was about 1.35 nm instead of 1.10 nm. IoU was 0.487 and area_ratio 0.63. I ran calibrate_twin, which fitted those values with 0 unexplained pixels. I replanned with 80 steps and measured again. IoU rose to 0.992, with a residual shift of 0 and area_ratio 0.999. I stopped there and did not spend more exposures on speculative changes."})
  -> {"ok": true}

IoU per exposure: [0.487, 0.9921]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. The drift was wrong: the true drift was about dx=0, dy=+1 px, not dx=2, dy=-1. The pattern was also underexposed: the fitted gain was about 0.75, and the fitted core blur was about 1.35 nm instead of 1.10 nm. IoU was 0.487 and area_ratio 0.63. I ran calibrate_twin, which fitted those values with 0 unexplained pixels. I replanned with 80 steps and measured again. IoU rose to 0.992, with a residual shift of 0 and area_ratio 0.999. I stopped there and did not spend more exposures on speculative changes.