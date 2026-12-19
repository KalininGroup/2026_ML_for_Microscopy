TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0292, "Dice": 0.0568, "edge_nm": 1.881, "pattern_present": true, "missed_px": 2375, "extra_px": 49, "target_px": 2448, "area_ratio": 0.05, "shift_px": {"sx": -3, "sy": 2}, "iou_after_shift_fix": 0.0498, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.819, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Very low IoU: almost nothing developed (underexposure, plus drift mismatch). Something did develop, so I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.141}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.8673, "Dice": 0.9289, "edge_nm": 0.245, "pattern_present": true, "missed_px": 89, "extra_px": 272, "target_px": 2448, "area_ratio": 1.075, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8673, "extra_near_edge_fraction": 0.0, "saturated_px": 261, "mean_dose": 1.141, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
CLAUDE: Drift is corrected (shift 0). The remaining error is slight overexposure (area ratio 1.075). I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.161}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9033, "Dice": 0.9492, "edge_nm": 0.191, "pattern_present": true, "missed_px": 57, "extra_px": 199, "target_px": 2448, "area_ratio": 1.058, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9033, "extra_near_edge_fraction": 0.0, "saturated_px": 776, "mean_dose": 1.161, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
CLAUDE: The IoU is now 0.903. The fit hasn't changed, so the model is right. The planner just needs to converge further. I'll replan again.
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.15}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9063, "Dice": 0.9508, "edge_nm": 0.184, "pattern_present": true, "missed_px": 59, "extra_px": 188, "target_px": 2448, "area_ratio": 1.053, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9063, "extra_near_edge_fraction": 0.0, "saturated_px": 1106, "mean_dose": 1.15, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
CLAUDE: The gains are leveling off, so I'll stop here.
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief. It had a pixel drift error (the true drift was about dx=-1, dy=2 against the nominal dx=2, dy=-1). It also had underexposure, with a true gain of about 0.82 against 1.0, and the core blur was wider than assumed (about 1.45 nm against 1.10 nm). Almost nothing developed, so IoU was 0.03. Calibrating the twin on that exposure and replanning removed the drift (shift 0,0) and raised IoU to 0.87. Two more replans at the same fitted belief brought IoU to 0.906. The remaining error is mild overexposure (area ratio about 1.05, about 190 extra pixels), and gains had flattened, so I stopped."})
  -> {"ok": true}

IoU per exposure: [0.0292, 0.8673, 0.9033, 0.9063]
Diagnosis: The first exposure was planned at the nominal belief. It had a pixel drift error (the true drift was about dx=-1, dy=2 against the nominal dx=2, dy=-1). It also had underexposure, with a true gain of about 0.82 against 1.0, and the core blur was wider than assumed (about 1.45 nm against 1.10 nm). Almost nothing developed, so IoU was 0.03. Calibrating the twin on that exposure and replanning removed the drift (shift 0,0) and raised IoU to 0.87. Two more replans at the same fitted belief brought IoU to 0.906. The remaining error is mild overexposure (area ratio about 1.05, about 190 extra pixels), and gains had flattened, so I stopped.