TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2205, "Dice": 0.3613, "edge_nm": 0.573, "pattern_present": true, "missed_px": 951, "extra_px": 290, "target_px": 1302, "area_ratio": 0.492, "shift_px": {"sx": 1, "sy": 0}, "iou_after_shift_fix": 0.4923, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.536, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a pattern present: there's drift and underexposure (area ratio 0.49). I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.687}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1302, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 25, "mean_dose": 0.687, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. There was a drift: the real shift was about dx=4, dy=0 px, not the assumed dx=2, dy=-1. There was also underexposure: the fitted gain was about 0.87, and the blur was wider than assumed (core about 1.35 nm). Together these gave IoU 0.22 and an area ratio of 0.49. I ran calibrate_twin on the first exposure, which set the belief to dx=4, dy=0, gain 0.87, core 1.35 nm. I then replanned with 80 steps. The second exposure reached IoU 1.0, with 0 missed and 0 extra pixels. It had 25 saturated pixels, which didn't affect the match."})
  -> {"ok": true}

IoU per exposure: [0.2205, 1.0]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. There was a drift: the real shift was about dx=4, dy=0 px, not the assumed dx=2, dy=-1. There was also underexposure: the fitted gain was about 0.87, and the blur was wider than assumed (core about 1.35 nm). Together these gave IoU 0.22 and an area ratio of 0.49. I ran calibrate_twin on the first exposure, which set the belief to dx=4, dy=0, gain 0.87, core 1.35 nm. I then replanned with 80 steps. The second exposure reached IoU 1.0, with 0 missed and 0 extra pixels. It had 25 saturated pixels, which didn't affect the match.