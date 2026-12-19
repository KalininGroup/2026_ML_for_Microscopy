TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 1054, "extra_px": 0, "target_px": 1054, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.521, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed, which points to underexposure. I'll lower the believed gain and widen the core blur, as the workflow says.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.687}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.5103, "Dice": 0.6757, "edge_nm": 1.221, "pattern_present": true, "missed_px": 482, "extra_px": 67, "target_px": 1054, "area_ratio": 0.606, "shift_px": {"sx": 1, "sy": 2}, "iou_after_shift_fix": 0.6063, "extra_near_edge_fraction": 0.0, "saturated_px": 463, "mean_dose": 0.687, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed this time, but IoU is 0.51 and the area ratio is 0.61, so it's still underexposed with some drift. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.801}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9934, "Dice": 0.9967, "edge_nm": 0.003, "pattern_present": true, "missed_px": 7, "extra_px": 0, "target_px": 1054, "area_ratio": 0.993, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9934, "extra_near_edge_fraction": 0.0, "saturated_px": 370, "mean_dose": 0.801, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief and developed nothing, so the process was underexposed. The true gain was lower than assumed, the core blur was wider, and there was a drift error. I lowered the believed gain to 0.8 and widened the core to 1.27 nm. That produced a partial pattern with IoU 0.51 and a residual shift. Calibrating on both exposures gave drift dx=3, dy=2 px, gain 0.78 and core 1.55 nm. After a replan with that belief, IoU rose to 0.993 with 7 missed pixels, no extra pixels and zero shift. I stopped there and did not spend another exposure on a speculative change."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.5103, 0.9934]
Diagnosis: The first exposure was planned at the nominal belief and developed nothing, so the process was underexposed. The true gain was lower than assumed, the core blur was wider, and there was a drift error. I lowered the believed gain to 0.8 and widened the core to 1.27 nm. That produced a partial pattern with IoU 0.51 and a residual shift. Calibrating on both exposures gave drift dx=3, dy=2 px, gain 0.78 and core 1.55 nm. After a replan with that belief, IoU rose to 0.993 with 7 missed pixels, no extra pixels and zero shift. I stopped there and did not spend another exposure on a speculative change.