TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3451, "Dice": 0.5131, "edge_nm": 0.691, "pattern_present": true, "missed_px": 584, "extra_px": 158, "target_px": 975, "area_ratio": 0.563, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.5631, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.503, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Pattern is underexposed (area ratio 0.56) and shifted. Calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.669}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9979, "Dice": 0.999, "edge_nm": 0.001, "pattern_present": true, "missed_px": 2, "extra_px": 0, "target_px": 975, "area_ratio": 0.998, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9979, "extra_near_edge_fraction": 0.0, "saturated_px": 238, "mean_dose": 0.669, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}}
TOOL finish({"diagnosis": "The first exposure, planned at nominal belief, had two errors. There was a drift of about 4 px in x (the planner assumed 2, -1), and the pattern was underexposed (gain about 0.87, core blur about 1.35 nm), so the area ratio was 0.56 and IoU 0.35. I ran calibrate_twin, which fitted dx=4, dy=0, gain 0.87 and core 1.35 nm. I then replanned with 80 steps. The second exposure reached IoU 0.998 with 2 missed pixels, no extra pixels and no residual shift. I stopped there."})
  -> {"ok": true}

IoU per exposure: [0.3451, 0.9979]
Diagnosis: The first exposure, planned at nominal belief, had two errors. There was a drift of about 4 px in x (the planner assumed 2, -1), and the pattern was underexposed (gain about 0.87, core blur about 1.35 nm), so the area ratio was 0.56 and IoU 0.35. I ran calibrate_twin, which fitted dx=4, dy=0, gain 0.87 and core 1.35 nm. I then replanned with 80 steps. The second exposure reached IoU 0.998 with 2 missed pixels, no extra pixels and no residual shift. I stopped there.