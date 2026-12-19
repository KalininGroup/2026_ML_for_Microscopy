TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2713, "Dice": 0.4268, "edge_nm": 1.969, "pattern_present": true, "missed_px": 448, "extra_px": 186, "target_px": 684, "area_ratio": 0.617, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.617, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.445, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The pattern is shifted by (+3, -1) px, so the true drift is about (5, -2). The area ratio is also low (0.62). I'll fix the drift first.
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.517}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.5494, "Dice": 0.7092, "edge_nm": 1.24, "pattern_present": true, "missed_px": 306, "extra_px": 4, "target_px": 684, "area_ratio": 0.558, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.5494, "extra_near_edge_fraction": 0.0, "saturated_px": 38, "mean_dose": 0.517, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.606}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.8002, "Dice": 0.889, "edge_nm": 0.278, "pattern_present": true, "missed_px": 31, "extra_px": 132, "target_px": 684, "area_ratio": 1.148, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8002, "extra_near_edge_fraction": 0.0, "saturated_px": 112, "mean_dose": 0.606, "believed": {"dx": 5, "dy": -2, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Diagnosis: a slight overexposure. The area ratio is 1.15, so the gain correction overshot. I'll move the believed gain back to 0.88.
TOOL update_twin_belief({"gain": 0.88})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.88, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.522}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.845, "Dice": 0.916, "edge_nm": 0.199, "pattern_present": true, "missed_px": 106, "extra_px": 0, "target_px": 684, "area_ratio": 0.845, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.845, "extra_near_edge_fraction": 0.0, "saturated_px": 121, "mean_dose": 0.522, "believed": {"dx": 5, "dy": -2, "gain": 0.88, "core_nm": 1.1}}
CLAUDE: Diagnosis: slight underexposure, with an area ratio of 0.85 and no extra pixels. The right gain is between 0.8 and 0.88, so I'll try 0.84.
TOOL update_twin_belief({"gain": 0.84})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.84, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.525}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.8965, "Dice": 0.9454, "edge_nm": 0.156, "pattern_present": true, "missed_px": 52, "extra_px": 21, "target_px": 684, "area_ratio": 0.955, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8965, "extra_near_edge_fraction": 0.0, "saturated_px": 197, "mean_dose": 0.525, "believed": {"dx": 5, "dy": -2, "gain": 0.84, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. First, a drift error: the true drift was about (5, -2) px against the nominal (2, -1). The first measurement showed a (+3, -1) shift, and correcting the believed drift removed it. Second, a gain error: the true gain was lower than the nominal 1.0, which showed up as underexposure with missed pixels and an area ratio of 0.56. A believed gain of 0.8 overshot (area ratio 1.15), and 0.88 undershot (0.85). A believed gain of 0.84 gave IoU 0.8965, up from 0.27, with area ratio 0.955. I did not test a wider core, which might fix the remaining 52 missed and 21 extra pixels. I stopped with one exposure unused."})
  -> {"ok": true}

IoU per exposure: [0.2713, 0.5494, 0.8002, 0.845, 0.8965]
Diagnosis: There were two errors. First, a drift error: the true drift was about (5, -2) px against the nominal (2, -1). The first measurement showed a (+3, -1) shift, and correcting the believed drift removed it. Second, a gain error: the true gain was lower than the nominal 1.0, which showed up as underexposure with missed pixels and an area ratio of 0.56. A believed gain of 0.8 overshot (area ratio 1.15), and 0.88 undershot (0.85). A believed gain of 0.84 gave IoU 0.8965, up from 0.27, with area ratio 0.955. I did not test a wider core, which might fix the remaining 52 missed and 21 extra pixels. I stopped with one exposure unused.