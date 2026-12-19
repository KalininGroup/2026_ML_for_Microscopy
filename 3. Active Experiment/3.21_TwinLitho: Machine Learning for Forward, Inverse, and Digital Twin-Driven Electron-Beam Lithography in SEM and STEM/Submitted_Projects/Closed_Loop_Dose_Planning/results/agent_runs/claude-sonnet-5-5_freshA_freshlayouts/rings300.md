TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0178, "Dice": 0.0351, "edge_nm": 1.413, "pattern_present": true, "missed_px": 1670, "extra_px": 147, "target_px": 1703, "area_ratio": 0.106, "shift_px": {"sx": 2, "sy": 0}, "iou_after_shift_fix": 0.1057, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.745, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: severe underexposure (area_ratio 0.106) plus a drift error of about (+2, 0) px. I'll fix the drift and lower the believed gain.
TOOL update_twin_belief({"dx": 4, "dy": -1, "gain": 0.85})
  -> {"believed": {"dx": 4, "dy": -1, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.935}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.4988, "Dice": 0.6656, "edge_nm": 0.58, "pattern_present": true, "missed_px": 263, "extra_px": 1184, "target_px": 1703, "area_ratio": 1.541, "shift_px": {"sx": 1, "sy": -1}, "iou_after_shift_fix": 0.6378, "extra_near_edge_fraction": 0.0, "saturated_px": 65, "mean_dose": 0.935, "believed": {"dx": 4, "dy": -1, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: overexposure (area_ratio 1.54) with a residual drift of (+1, −1) px. I'll update the drift and set the believed gain back up to 0.95.
TOOL update_twin_belief({"dx": 5, "dy": -2, "gain": 0.95})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.95, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.838}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.4702, "Dice": 0.6397, "edge_nm": 0.493, "pattern_present": true, "missed_px": 724, "extra_px": 379, "target_px": 1703, "area_ratio": 0.797, "shift_px": {"sx": 1, "sy": 0}, "iou_after_shift_fix": 0.4738, "extra_near_edge_fraction": 0.0, "saturated_px": 32, "mean_dose": 0.838, "believed": {"dx": 5, "dy": -2, "gain": 0.95, "core_nm": 1.1}}
CLAUDE: Diagnosis: slight underexposure (area_ratio 0.80) with a residual drift of +1 px in x. I'll set dx to 6 and the believed gain to 0.9.
TOOL update_twin_belief({"dx": 6, "gain": 0.9})
  -> {"believed": {"dx": 6, "dy": -2, "gain": 0.9, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.854}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.6081, "Dice": 0.7563, "edge_nm": 0.411, "pattern_present": true, "missed_px": 387, "extra_px": 461, "target_px": 1703, "area_ratio": 1.043, "shift_px": {"sx": -1, "sy": 0}, "iou_after_shift_fix": 0.7084, "extra_near_edge_fraction": 0.0, "saturated_px": 68, "mean_dose": 0.854, "believed": {"dx": 6, "dy": -2, "gain": 0.9, "core_nm": 1.1}}
CLAUDE: Diagnosis: the area is now balanced (ratio 1.04), but the drift overshot to −1 px in x. I'll go back to dx=5 and widen the believed core slightly, since the errors are not near the edges.
TOOL update_twin_belief({"dx": 5, "core_nm": 1.25})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.88}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.7966, "Dice": 0.8868, "edge_nm": 0.209, "pattern_present": true, "missed_px": 50, "extra_px": 372, "target_px": 1703, "area_ratio": 1.189, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7966, "extra_near_edge_fraction": 0.0, "saturated_px": 107, "mean_dose": 0.88, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
CLAUDE: Diagnosis: the drift is now correct (shift 0, 0) and the pattern is mildly overexposed (area_ratio 1.19). I'll raise the believed gain to 0.97.
TOOL update_twin_belief({"gain": 0.97})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.97, "core_nm": 1.25}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.811}
TOOL measure_current_exposure({})
  -> {"exposure_index": 6, "IoU": 0.5523, "Dice": 0.7116, "edge_nm": 0.421, "pattern_present": true, "missed_px": 715, "extra_px": 86, "target_px": 1703, "area_ratio": 0.631, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.5523, "extra_near_edge_fraction": 0.0, "saturated_px": 84, "mean_dose": 0.811, "believed": {"dx": 5, "dy": -2, "gain": 0.97, "core_nm": 1.25}}
TOOL finish({"diagnosis": "Initial error: drift plus underexposure. The nominal belief (dx=2, dy=-1, gain 1.0, core 1.1) gave IoU 0.018 with area_ratio 0.106. The true drift was about (5, -2) px. I got there in steps, because the shift readings were confounded by under- or overexposure, and one step overshot (dx=6 gave shift -1). The true gain was a bit below nominal, about 0.9, and the true core was wider than 1.1 nm, about 1.25. The best configuration was exposure 5, with belief dx=5, dy=-2, gain 0.9, core 1.25. It gave IoU 0.797, shift (0, 0) and area_ratio 1.19. I then raised the believed gain to 0.97 to trim the mild overexposure. That overcorrected, and IoU fell to 0.552 with area_ratio 0.63. The 6-exposure budget is now spent, so the final dose is worse than exposure 5. The belief to restore is gain about 0.9 to 0.93 with core 1.25 and drift (5, -2), followed by a replan. I did not verify that setting. Final measured IoU is 0.552; best measured was 0.797."})
  -> {"ok": true}

IoU per exposure: [0.0178, 0.4988, 0.4702, 0.6081, 0.7966, 0.5523]
Diagnosis: Initial error: drift plus underexposure. The nominal belief (dx=2, dy=-1, gain 1.0, core 1.1) gave IoU 0.018 with area_ratio 0.106. The true drift was about (5, -2) px. I got there in steps, because the shift readings were confounded by under- or overexposure, and one step overshot (dx=6 gave shift -1). The true gain was a bit below nominal, about 0.9, and the true core was wider than 1.1 nm, about 1.25. The best configuration was exposure 5, with belief dx=5, dy=-2, gain 0.9, core 1.25. It gave IoU 0.797, shift (0, 0) and area_ratio 1.19. I then raised the believed gain to 0.97 to trim the mild overexposure. That overcorrected, and IoU fell to 0.552 with area_ratio 0.63. The 6-exposure budget is now spent, so the final dose is worse than exposure 5. The belief to restore is gain about 0.9 to 0.93 with core 1.25 and drift (5, -2), followed by a replan. I did not verify that setting. Final measured IoU is 0.552; best measured was 0.797.