TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3525, "Dice": 0.5213, "edge_nm": 0.617, "pattern_present": true, "missed_px": 1406, "extra_px": 565, "target_px": 2479, "area_ratio": 0.661, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.6554, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.816, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error, with some underexposure. The pattern is shifted by (3, -1) px, so the true drift is about (5, -2). I'll fix the drift first.
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.876}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6483, "Dice": 0.7866, "edge_nm": 0.477, "pattern_present": true, "missed_px": 735, "extra_px": 211, "target_px": 2479, "area_ratio": 0.789, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6483, "extra_near_edge_fraction": 0.0, "saturated_px": 141, "mean_dose": 0.876, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure (area_ratio 0.79, with missed pixels far outnumbering extra ones). The true gain is probably lower than believed, so I'll lower the believed gain to 0.85.
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 1.018}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.7909, "Dice": 0.8832, "edge_nm": 0.422, "pattern_present": true, "missed_px": 13, "extra_px": 639, "target_px": 2479, "area_ratio": 1.253, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7909, "extra_near_edge_fraction": 0.0, "saturated_px": 132, "mean_dose": 1.018, "believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: overexposure from overcorrecting the gain. Missed pixels are almost gone (13), but extra pixels are 639. The true gain is between 0.85 and 1.0, so I'll try 0.92.
TOOL update_twin_belief({"gain": 0.92})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.943}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.8148, "Dice": 0.8979, "edge_nm": 0.313, "pattern_present": true, "missed_px": 187, "extra_px": 334, "target_px": 2479, "area_ratio": 1.059, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8148, "extra_near_edge_fraction": 0.0, "saturated_px": 161, "mean_dose": 0.943, "believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.1}}
CLAUDE: Diagnosis: the area is now about right (1.06), but there are both missed (187) and extra (334) pixels. That points to a core-width mismatch, so I'll widen the believed core to 1.3 nm.
TOOL update_twin_belief({"core_nm": 1.3})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.3}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.957}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.8643, "Dice": 0.9272, "edge_nm": 0.238, "pattern_present": true, "missed_px": 136, "extra_px": 232, "target_px": 2479, "area_ratio": 1.039, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8643, "extra_near_edge_fraction": 0.0, "saturated_px": 322, "mean_dose": 0.957, "believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.3}}
CLAUDE: Widening the core helped, taking IoU from 0.815 to 0.864. I'll widen it a bit more, to 1.5 nm.
TOOL update_twin_belief({"core_nm": 1.5})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.5}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.965}
TOOL measure_current_exposure({})
  -> {"exposure_index": 6, "IoU": 0.8262, "Dice": 0.9048, "edge_nm": 0.298, "pattern_present": true, "missed_px": 230, "extra_px": 243, "target_px": 2479, "area_ratio": 1.005, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8262, "extra_near_edge_fraction": 0.0, "saturated_px": 494, "mean_dose": 0.965, "believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.5}}
CLAUDE: IoU dropped to 0.826 at core 1.5, so 1.3 nm was better. I've used all 6 exposures. I'll set the belief back to the best one (core 1.3) and replan, then finish.
TOOL update_twin_belief({"core_nm": 1.3})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.92, "core_nm": 1.3}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.961}
TOOL finish({"diagnosis": "The first exposure showed two errors: a drift error (the pattern was shifted by (+3,-1) px, so the true drift was about (5,-2) rather than the nominal (2,-1)) and underexposure. Correcting the drift raised IoU from 0.35 to 0.65. Lowering the believed gain to 0.85 overshot (area ratio 1.25), and 0.92 fixed the area (IoU 0.81). The remaining error was a core-width mismatch (both missed and extra pixels). Widening the believed core to 1.3 nm gave the best measured result, IoU 0.864. Going to 1.5 nm was worse (IoU 0.826). The final belief is drift (5,-2), gain 0.92, core 1.3 nm, and I replanned at that belief after the last exposure. I did not measure that final plan. The best measured IoU was 0.864."})
  -> {"ok": true}

IoU per exposure: [0.3525, 0.6483, 0.7909, 0.8148, 0.8643, 0.8262]
Diagnosis: The first exposure showed two errors: a drift error (the pattern was shifted by (+3,-1) px, so the true drift was about (5,-2) rather than the nominal (2,-1)) and underexposure. Correcting the drift raised IoU from 0.35 to 0.65. Lowering the believed gain to 0.85 overshot (area ratio 1.25), and 0.92 fixed the area (IoU 0.81). The remaining error was a core-width mismatch (both missed and extra pixels). Widening the believed core to 1.3 nm gave the best measured result, IoU 0.864. Going to 1.5 nm was worse (IoU 0.826). The final belief is drift (5,-2), gain 0.92, core 1.3 nm, and I replanned at that belief after the last exposure. I did not measure that final plan. The best measured IoU was 0.864.