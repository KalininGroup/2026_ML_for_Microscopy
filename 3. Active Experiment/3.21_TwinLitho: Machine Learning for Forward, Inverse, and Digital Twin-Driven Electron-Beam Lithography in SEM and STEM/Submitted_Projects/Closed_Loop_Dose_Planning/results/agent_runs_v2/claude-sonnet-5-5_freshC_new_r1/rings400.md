TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2801, "Dice": 0.4376, "edge_nm": 0.794, "pattern_present": true, "missed_px": 1644, "extra_px": 667, "target_px": 2543, "area_ratio": 0.616, "shift_px": {"sx": -5, "sy": -1}, "iou_after_shift_fix": 0.5896, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.837, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Low IoU with a large shift (sx -5) and underexposure (area ratio 0.62). Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.058}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9103, "Dice": 0.953, "edge_nm": 0.195, "pattern_present": true, "missed_px": 67, "extra_px": 177, "target_px": 2543, "area_ratio": 1.043, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9103, "extra_near_edge_fraction": 0.0, "saturated_px": 255, "mean_dose": 1.058, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
CLAUDE: Drift is fixed (shift 0), and IoU is 0.91. I'll recalibrate with both exposures and replan.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.089}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9253, "Dice": 0.9612, "edge_nm": 0.167, "pattern_present": true, "missed_px": 64, "extra_px": 136, "target_px": 2543, "area_ratio": 1.028, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9253, "extra_near_edge_fraction": 0.0, "saturated_px": 619, "mean_dose": 1.089, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.088}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9279, "Dice": 0.9626, "edge_nm": 0.164, "pattern_present": true, "missed_px": 61, "extra_px": 132, "target_px": 2543, "area_ratio": 1.028, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9279, "extra_near_edge_fraction": 0.0, "saturated_px": 1018, "mean_dose": 1.088, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief, which was wrong in three ways. The real drift was about 5 px off in x (the fit gave dx=-3, dy=-2). The effective gain was lower (about 0.85), so the pattern was underexposed (area ratio 0.62). The core blur was wider (about 1.4 nm). Calibrating on the first exposure and replanning removed the shift and brought IoU from 0.28 to 0.91. Two more replans raised it to 0.928. The fit stayed stable at dx=-3, dy=-2, gain 0.85, core 1.4 nm, with 0 unexplained pixels. The remaining error is about 60 missed and 130 extra pixels. It is probably a limit of the dose optimisation, not a calibration error, because the IoU gains were flattening out."})
  -> {"ok": true}

IoU per exposure: [0.2801, 0.9103, 0.9253, 0.9279]
Diagnosis: The first exposure used the nominal belief, which was wrong in three ways. The real drift was about 5 px off in x (the fit gave dx=-3, dy=-2). The effective gain was lower (about 0.85), so the pattern was underexposed (area ratio 0.62). The core blur was wider (about 1.4 nm). Calibrating on the first exposure and replanning removed the shift and brought IoU from 0.28 to 0.91. Two more replans raised it to 0.928. The fit stayed stable at dx=-3, dy=-2, gain 0.85, core 1.4 nm, with 0 unexplained pixels. The remaining error is about 60 missed and 130 extra pixels. It is probably a limit of the dose optimisation, not a calibration error, because the IoU gains were flattening out.