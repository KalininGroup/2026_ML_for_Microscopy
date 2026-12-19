TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4687, "Dice": 0.6383, "edge_nm": 1.774, "pattern_present": true, "missed_px": 659, "extra_px": 351, "target_px": 1550, "area_ratio": 0.801, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.8013, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.686, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The pattern is displaced by (2, 1) px, and fixing the shift alone would raise IoU to 0.80. I'll set the believed drift to (4, 0) and replan.
TOOL update_twin_belief({"dx": 4, "dy": 0})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.7}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6761, "Dice": 0.8068, "edge_nm": 1.297, "pattern_present": true, "missed_px": 502, "extra_px": 0, "target_px": 1550, "area_ratio": 0.676, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6761, "extra_near_edge_fraction": 0.0, "saturated_px": 15, "mean_dose": 0.7, "believed": {"dx": 4, "dy": 0, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure. The drift is now correct, but the area ratio is 0.68 and 502 px are missed with no extra pixels. I'll lower the believed gain to 0.85 and replan.
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.799}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.8323, "Dice": 0.9085, "edge_nm": 1.006, "pattern_present": true, "missed_px": 260, "extra_px": 0, "target_px": 1550, "area_ratio": 0.832, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8323, "extra_near_edge_fraction": 0.0, "saturated_px": 178, "mean_dose": 0.799, "believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.1}}
TOOL update_twin_belief({"core_nm": 1.3})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.3}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.816}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9871, "Dice": 0.9935, "edge_nm": 0.008, "pattern_present": true, "missed_px": 20, "extra_px": 0, "target_px": 1550, "area_ratio": 0.987, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9871, "extra_near_edge_fraction": 0.0, "saturated_px": 361, "mean_dose": 0.816, "believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.3}}
CLAUDE: IoU is 0.987 with only 20 px missed, so I'm stopping here.
TOOL finish({"diagnosis": "Three errors in the nominal belief. First, a drift error: the pattern was displaced by (+2, +1) px, so the true drift is about (4, 0) rather than (2, -1). Second, an underexposure from lower true gain (about 0.85 rather than 1.0). Third, a core wider than believed (about 1.3 nm rather than 1.1 nm), which caused the remaining thin or missing pattern. Correcting the drift, then the gain, then the core and replanning each time raised IoU from 0.469 to 0.676, 0.832 and finally 0.987. I used 4 of the 6 exposures."})
  -> {"ok": true}

IoU per exposure: [0.4687, 0.6761, 0.8323, 0.9871]
Diagnosis: Three errors in the nominal belief. First, a drift error: the pattern was displaced by (+2, +1) px, so the true drift is about (4, 0) rather than (2, -1). Second, an underexposure from lower true gain (about 0.85 rather than 1.0). Third, a core wider than believed (about 1.3 nm rather than 1.1 nm), which caused the remaining thin or missing pattern. Correcting the drift, then the gain, then the core and replanning each time raised IoU from 0.469 to 0.676, 0.832 and finally 0.987. I used 4 of the 6 exposures.