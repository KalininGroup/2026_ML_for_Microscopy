TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 150, "extra_px": 0, "target_px": 150, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 53, "mean_dose": 0.149, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). I'll lower the believed gain and widen the core, as instructed.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.174}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0347, "Dice": 0.067, "edge_nm": 0.906, "pattern_present": true, "missed_px": 144, "extra_px": 23, "target_px": 150, "area_ratio": 0.193, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.1933, "extra_near_edge_fraction": 0.0, "saturated_px": 148, "mean_dose": 0.174, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
CLAUDE: Calibration fit gives drift (0, 1), gain 0.8 and core 1.5 nm, with no unexplained pixels. I'll replan with those values.
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.217}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 150, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 61, "mean_dose": 0.217, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief, and nothing developed. The cause was underexposure: the real gain was lower than assumed, and the blur and drift were also wrong. I lowered the believed gain to 0.8 and widened the core to 1.27 nm. That gave a partial pattern with IoU 0.03. Calibration on both exposures then fitted drift (0, +1 px), gain 0.8 and core blur 1.5 nm. The nominal drift was (2, -1) and the nominal core was 1.1 nm. After replanning with the fitted values, the third exposure matched the target exactly, with IoU 1.0 and no shift."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0347, 1.0]
Diagnosis: The first exposure used the nominal belief, and nothing developed. The cause was underexposure: the real gain was lower than assumed, and the blur and drift were also wrong. I lowered the believed gain to 0.8 and widened the core to 1.27 nm. That gave a partial pattern with IoU 0.03. Calibration on both exposures then fitted drift (0, +1 px), gain 0.8 and core blur 1.5 nm. The nominal drift was (2, -1) and the nominal core was 1.1 nm. After replanning with the fitted values, the third exposure matched the target exactly, with IoU 1.0 and no shift.