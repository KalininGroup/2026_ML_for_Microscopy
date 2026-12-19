TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2912, "Dice": 0.451, "edge_nm": 1.09, "pattern_present": true, "missed_px": 1569, "extra_px": 157, "target_px": 2278, "area_ratio": 0.38, "shift_px": {"sx": -2, "sy": 2}, "iou_after_shift_fix": 0.3783, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.815, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a drift offset and underexposure (area ratio 0.38). I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.089}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9347, "Dice": 0.9662, "edge_nm": 0.166, "pattern_present": true, "missed_px": 46, "extra_px": 110, "target_px": 2278, "area_ratio": 1.028, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9347, "extra_near_edge_fraction": 0.0, "saturated_px": 416, "mean_dose": 1.089, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
CLAUDE: Good: IoU 0.935. I'll recalibrate with both exposures and replan.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.112}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9547, "Dice": 0.9768, "edge_nm": 0.126, "pattern_present": true, "missed_px": 25, "extra_px": 82, "target_px": 2278, "area_ratio": 1.025, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9547, "extra_near_edge_fraction": 0.0, "saturated_px": 1006, "mean_dose": 1.112, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
CLAUDE: Improved to 0.955. One more refinement.
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.113}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9551, "Dice": 0.977, "edge_nm": 0.125, "pattern_present": true, "missed_px": 24, "extra_px": 82, "target_px": 2278, "area_ratio": 1.025, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9551, "extra_near_edge_fraction": 0.0, "saturated_px": 1336, "mean_dose": 1.113, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
CLAUDE: Converged; I'm finishing here.
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. There was a drift mismatch: the measured shift was (-2, +2) px, against a believed dx=2, dy=-1. There was also underexposure: gain was about 0.8 and the blur was wider than assumed, so the area ratio was only 0.38 and IoU was 0.29. Calibration fitted dx=0, dy=1, gain=0.8 and core=1.5 nm. After a replan with that belief, IoU rose to 0.935, and then to about 0.955 after two further replans. The residual error is a few tens of missed and extra pixels near edges. The dose is also saturating in places, so more replanning gave almost no further gain."})
  -> {"ok": true}

IoU per exposure: [0.2912, 0.9347, 0.9547, 0.9551]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. There was a drift mismatch: the measured shift was (-2, +2) px, against a believed dx=2, dy=-1. There was also underexposure: gain was about 0.8 and the blur was wider than assumed, so the area ratio was only 0.38 and IoU was 0.29. Calibration fitted dx=0, dy=1, gain=0.8 and core=1.5 nm. After a replan with that belief, IoU rose to 0.935, and then to about 0.955 after two further replans. The residual error is a few tens of missed and extra pixels near edges. The dose is also saturating in places, so more replanning gave almost no further gain.