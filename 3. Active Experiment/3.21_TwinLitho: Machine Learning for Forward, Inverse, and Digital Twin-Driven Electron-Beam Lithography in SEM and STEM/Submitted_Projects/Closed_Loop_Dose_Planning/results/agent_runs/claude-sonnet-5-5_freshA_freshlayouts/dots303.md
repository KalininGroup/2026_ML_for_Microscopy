TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2579, "Dice": 0.41, "edge_nm": 0.905, "pattern_present": true, "missed_px": 637, "extra_px": 402, "target_px": 998, "area_ratio": 0.765, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.7645, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.506, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (3, -1) and IoU after the shift fix is 0.76. I'll correct the drift first, to dx=5 and dy=-2.
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.567}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.5872, "Dice": 0.7399, "edge_nm": 0.427, "pattern_present": true, "missed_px": 412, "extra_px": 0, "target_px": 998, "area_ratio": 0.587, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.5872, "extra_near_edge_fraction": 0.0, "saturated_px": 18, "mean_dose": 0.567, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure. The drift is fixed, but the area ratio is 0.59 with no extra pixels. The true gain is probably lower than believed, so I'll lower the believed gain to 0.8.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.696}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.8677, "Dice": 0.9292, "edge_nm": 0.144, "pattern_present": true, "missed_px": 1, "extra_px": 151, "target_px": 998, "area_ratio": 1.15, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8677, "extra_near_edge_fraction": 0.0, "saturated_px": 116, "mean_dose": 0.696, "believed": {"dx": 5, "dy": -2, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Diagnosis: slight overexposure. The area ratio is 1.15 and there are 151 extra pixels, so I overshot the gain. I'll set the believed gain to 0.88.
TOOL update_twin_belief({"gain": 0.88})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.88, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.594}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9719, "Dice": 0.9858, "edge_nm": 0.021, "pattern_present": true, "missed_px": 28, "extra_px": 0, "target_px": 998, "area_ratio": 0.972, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9719, "extra_near_edge_fraction": 0.0, "saturated_px": 149, "mean_dose": 0.594, "believed": {"dx": 5, "dy": -2, "gain": 0.88, "core_nm": 1.1}}
TOOL update_twin_belief({"gain": 0.86})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.581}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.981, "Dice": 0.9904, "edge_nm": 0.016, "pattern_present": true, "missed_px": 19, "extra_px": 0, "target_px": 998, "area_ratio": 0.981, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.981, "extra_near_edge_fraction": 0.0, "saturated_px": 306, "mean_dose": 0.581, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. First, a drift error: the true drift was about (5, -2) px, not the nominal (2, -1). Correcting the believed drift took IoU from 0.26 to 0.59. Second, a gain error that caused underexposure: the true gain was lower than believed. Lowering the believed gain to 0.8 overshot and gave slight overexposure (IoU 0.87). Settling at about 0.86 gave IoU 0.981 with zero extra pixels. Core width was left at the nominal 1.1 nm. I used 5 of the 6 exposures."})
  -> {"ok": true}

IoU per exposure: [0.2579, 0.5872, 0.8677, 0.9719, 0.981]
Diagnosis: There were two errors. First, a drift error: the true drift was about (5, -2) px, not the nominal (2, -1). Correcting the believed drift took IoU from 0.26 to 0.59. Second, a gain error that caused underexposure: the true gain was lower than believed. Lowering the believed gain to 0.8 overshot and gave slight overexposure (IoU 0.87). Settling at about 0.86 gave IoU 0.981 with zero extra pixels. Core width was left at the nominal 1.1 nm. I used 5 of the 6 exposures.