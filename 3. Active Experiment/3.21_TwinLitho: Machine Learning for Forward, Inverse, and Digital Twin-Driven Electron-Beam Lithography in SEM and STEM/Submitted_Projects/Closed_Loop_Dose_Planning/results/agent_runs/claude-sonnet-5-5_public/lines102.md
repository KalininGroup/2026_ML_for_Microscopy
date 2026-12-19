TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5285, "Dice": 0.6915, "edge_nm": 0.955, "pattern_present": true, "missed_px": 696, "extra_px": 594, "target_px": 2142, "area_ratio": 0.952, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.9524, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.83, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (2,1), and IoU would reach 0.95 after a shift fix. I'll set the believed drift to (4,0) and replan.
TOOL update_twin_belief({"dx": 4, "dy": 0})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.791}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.7344, "Dice": 0.8468, "edge_nm": 0.416, "pattern_present": true, "missed_px": 569, "extra_px": 0, "target_px": 2142, "area_ratio": 0.734, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7344, "extra_near_edge_fraction": 0.0, "saturated_px": 76, "mean_dose": 0.791, "believed": {"dx": 4, "dy": 0, "gain": 1.0, "core_nm": 1.1}}
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.935}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9907, "Dice": 0.9953, "edge_nm": 0.007, "pattern_present": true, "missed_px": 20, "extra_px": 0, "target_px": 2142, "area_ratio": 0.991, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9907, "extra_near_edge_fraction": 0.0, "saturated_px": 309, "mean_dose": 0.935, "believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.1}}
TOOL finish({"diagnosis": "Two errors. First, a drift error: the true drift was about (4,0) px, not the nominal (2,-1). Second, a gain error: the true gain was lower than believed, about 0.85 instead of 1.0, which caused underexposure with area_ratio 0.73. I fixed the drift from shift_px and then lowered the believed gain to 0.85, and each fix was followed by a replan. IoU went from 0.53 to 0.73 to 0.99, with only 20 missed pixels and no extra pixels left. I stopped at 3 of the 6 exposures because the remaining error was small and the core estimate looked adequate."})
  -> {"ok": true}

IoU per exposure: [0.5285, 0.7344, 0.9907]
Diagnosis: Two errors. First, a drift error: the true drift was about (4,0) px, not the nominal (2,-1). Second, a gain error: the true gain was lower than believed, about 0.85 instead of 1.0, which caused underexposure with area_ratio 0.73. I fixed the drift from shift_px and then lowered the believed gain to 0.85, and each fix was followed by a replan. IoU went from 0.53 to 0.73 to 0.99, with only 20 missed pixels and no extra pixels left. I stopped at 3 of the 6 exposures because the remaining error was small and the core estimate looked adequate.