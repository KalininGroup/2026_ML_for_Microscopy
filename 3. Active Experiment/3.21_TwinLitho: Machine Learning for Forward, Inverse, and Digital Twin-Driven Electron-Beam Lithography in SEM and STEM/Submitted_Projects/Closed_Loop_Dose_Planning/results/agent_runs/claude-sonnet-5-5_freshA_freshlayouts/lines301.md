TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.241, "Dice": 0.3883, "edge_nm": 0.992, "pattern_present": true, "missed_px": 585, "extra_px": 549, "target_px": 945, "area_ratio": 0.962, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.9619, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.397, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift fix alone would bring IoU to about 0.96. I'll set the believed drift to dx=5, dy=-2.
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.457}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6575, "Dice": 0.7934, "edge_nm": 0.472, "pattern_present": true, "missed_px": 229, "extra_px": 144, "target_px": 945, "area_ratio": 0.91, "shift_px": {"sx": 1, "sy": 0}, "iou_after_shift_fix": 0.9101, "extra_near_edge_fraction": 0.0, "saturated_px": 3, "mean_dose": 0.457, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: there's still a residual drift of 1 px in x. I'll set dx=6.
TOOL update_twin_belief({"dx": 6})
  -> {"believed": {"dx": 6, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.388}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.581, "Dice": 0.7349, "edge_nm": 0.502, "pattern_present": true, "missed_px": 396, "extra_px": 0, "target_px": 945, "area_ratio": 0.581, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.581, "extra_near_edge_fraction": 0.0, "saturated_px": 3, "mean_dose": 0.388, "believed": {"dx": 6, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: the drift is now correct, and the remaining error is underexposure. It shows as missed pixels, area_ratio 0.58 and no extra pixels. I'll lower the believed gain to 0.85.
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": 6, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.449}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.6649, "Dice": 0.7987, "edge_nm": 0.478, "pattern_present": true, "missed_px": 195, "extra_px": 183, "target_px": 945, "area_ratio": 0.987, "shift_px": {"sx": -1, "sy": 0}, "iou_after_shift_fix": 0.9873, "extra_near_edge_fraction": 0.0, "saturated_px": 8, "mean_dose": 0.449, "believed": {"dx": 6, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: the area is now right (0.987) but the pattern is shifted by -1 px in x. The earlier dx=6 was partly compensating for the underdose, so I'll set dx=5.
TOOL update_twin_belief({"dx": 5})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.443}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9873, "Dice": 0.9936, "edge_nm": 0.008, "pattern_present": true, "missed_px": 12, "extra_px": 0, "target_px": 945, "area_ratio": 0.987, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9873, "extra_near_edge_fraction": 0.0, "saturated_px": 12, "mean_dose": 0.443, "believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. The first was a drift error: the true drift was about (5, -2) px, not the nominal (2, -1). The second was a gain error: the true gain was lower than believed, about 0.85, which caused underexposure. Setting the believed drift to dx=5, dy=-2 and the believed gain to 0.85, then replanning, raised IoU from 0.24 to 0.987 with no residual shift. An intermediate dx=6 was a wrong step, because the underdose had skewed the shift reading. The core stayed at 1.1 nm. The 12 missed pixels are saturated pixels."})
  -> {"ok": true}

IoU per exposure: [0.241, 0.6575, 0.581, 0.6649, 0.9873]
Diagnosis: There were two errors. The first was a drift error: the true drift was about (5, -2) px, not the nominal (2, -1). The second was a gain error: the true gain was lower than believed, about 0.85, which caused underexposure. Setting the believed drift to dx=5, dy=-2 and the believed gain to 0.85, then replanning, raised IoU from 0.24 to 0.987 with no residual shift. An intermediate dx=6 was a wrong step, because the underdose had skewed the shift reading. The core stayed at 1.1 nm. The 12 missed pixels are saturated pixels.