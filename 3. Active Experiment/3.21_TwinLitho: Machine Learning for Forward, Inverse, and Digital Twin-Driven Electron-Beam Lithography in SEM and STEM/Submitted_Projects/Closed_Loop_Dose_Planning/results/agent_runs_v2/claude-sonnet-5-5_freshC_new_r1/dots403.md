TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 122, "extra_px": 0, "target_px": 122, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 48, "mean_dose": 0.142, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower gain and widen core per instructions.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.166}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0, "Dice": 0.0, "edge_nm": 1.785, "pattern_present": true, "missed_px": 122, "extra_px": 102, "target_px": 122, "area_ratio": 0.836, "shift_px": {"sx": -5, "sy": -1}, "iou_after_shift_fix": 0.8361, "extra_near_edge_fraction": 0.0, "saturated_px": 133, "mean_dose": 0.166, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed, but it's shifted. Calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.187}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9839, "Dice": 0.9919, "edge_nm": 0.013, "pattern_present": true, "missed_px": 0, "extra_px": 2, "target_px": 122, "area_ratio": 1.016, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9839, "extra_near_edge_fraction": 0.0, "saturated_px": 1, "mean_dose": 0.187, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The plan used the nominal belief, and the first exposure was underexposed. Nothing developed (IoU 0). I lowered the believed gain and widened the core blur. The second exposure then developed a pattern shifted about 5 px in x, which gave IoU 0 even though the shape was close (IoU 0.84 after a shift fix). Calibration fitted drift dx=-3, dy=-2 px, gain 0.85 and core 1.4 nm. The nominal drift was wrong, mainly in sign and size along x. After replanning with that fit, IoU on the third exposure was 0.984, with 0 missed pixels, 2 extra pixels and no residual shift. I stopped there, because a further speculative change risked lowering the score."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0, 0.9839]
Diagnosis: The plan used the nominal belief, and the first exposure was underexposed. Nothing developed (IoU 0). I lowered the believed gain and widened the core blur. The second exposure then developed a pattern shifted about 5 px in x, which gave IoU 0 even though the shape was close (IoU 0.84 after a shift fix). Calibration fitted drift dx=-3, dy=-2 px, gain 0.85 and core 1.4 nm. The nominal drift was wrong, mainly in sign and size along x. After replanning with that fit, IoU on the third exposure was 0.984, with 0 missed pixels, 2 extra pixels and no residual shift. I stopped there, because a further speculative change risked lowering the score.