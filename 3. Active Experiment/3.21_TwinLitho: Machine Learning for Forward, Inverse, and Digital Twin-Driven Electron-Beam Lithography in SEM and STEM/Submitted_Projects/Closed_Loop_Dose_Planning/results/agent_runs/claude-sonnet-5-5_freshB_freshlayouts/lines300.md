TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.1746, "Dice": 0.2973, "edge_nm": 0.593, "pattern_present": true, "missed_px": 1300, "extra_px": 0, "target_px": 1575, "area_ratio": 0.175, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.1746, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.62, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure (area_ratio 0.175, missed_px 1300, no extra pixels). The true gain is probably lower than believed, or the core is wider. I'll lower the believed gain and replan.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.776}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.4069, "Dice": 0.5784, "edge_nm": 0.977, "pattern_present": true, "missed_px": 690, "extra_px": 600, "target_px": 1575, "area_ratio": 0.943, "shift_px": {"sx": -2, "sy": 1}, "iou_after_shift_fix": 0.9429, "extra_near_edge_fraction": 0.0, "saturated_px": 922, "mean_dose": 0.776, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (-2, +1), and IoU after the shift fix is 0.94. I'll set the believed drift to (0, 0) and replan.
TOOL update_twin_belief({"dx": 0, "dy": 0})
  -> {"believed": {"dx": 0, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.8}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.5644, "Dice": 0.7216, "edge_nm": 0.526, "pattern_present": true, "missed_px": 686, "extra_px": 0, "target_px": 1575, "area_ratio": 0.564, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.5644, "extra_near_edge_fraction": 0.0, "saturated_px": 17, "mean_dose": 0.8, "believed": {"dx": 0, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL update_twin_belief({"gain": 0.65})
  -> {"believed": {"dx": 0, "dy": 0, "gain": 0.65, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.999}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.7073, "Dice": 0.8286, "edge_nm": 0.478, "pattern_present": true, "missed_px": 26, "extra_px": 615, "target_px": 1575, "area_ratio": 1.374, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.727, "extra_near_edge_fraction": 0.0, "saturated_px": 45, "mean_dose": 0.999, "believed": {"dx": 0, "dy": 0, "gain": 0.65, "core_nm": 1.1}}
CLAUDE: Diagnosis: overexposure, since the gain overshot (area_ratio 1.37). There's also a small drift residual of sy=+1. I'll set gain to 0.72 and dy to 1.
TOOL update_twin_belief({"gain": 0.72, "dy": 1})
  -> {"believed": {"dx": 0, "dy": 1, "gain": 0.72, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.866}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9721, "Dice": 0.9858, "edge_nm": 0.025, "pattern_present": true, "missed_px": 44, "extra_px": 0, "target_px": 1575, "area_ratio": 0.972, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9721, "extra_near_edge_fraction": 0.0, "saturated_px": 40, "mean_dose": 0.866, "believed": {"dx": 0, "dy": 1, "gain": 0.72, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. The first was a drift error: the true drift was about (0, +1) px, not the nominal (2, -1). The second was a gain error: the true gain was about 0.72, not 1.0, which caused the severe underexposure (area_ratio 0.175). I fixed the gain first, then the drift from shift_px, then refined the gain (0.8 \u2192 0.65 overshot \u2192 0.72) and set dy=1. IoU went from 0.17 to 0.972 in 5 exposures. The core stayed at 1.1 nm. The remaining 44 missed pixels are small and I left them alone."})
  -> {"ok": true}

IoU per exposure: [0.1746, 0.4069, 0.5644, 0.7073, 0.9721]
Diagnosis: There were two errors. The first was a drift error: the true drift was about (0, +1) px, not the nominal (2, -1). The second was a gain error: the true gain was about 0.72, not 1.0, which caused the severe underexposure (area_ratio 0.175). I fixed the gain first, then the drift from shift_px, then refined the gain (0.8 → 0.65 overshot → 0.72) and set dy=1. IoU went from 0.17 to 0.972 in 5 exposures. The core stayed at 1.1 nm. The remaining 44 missed pixels are small and I left them alone.