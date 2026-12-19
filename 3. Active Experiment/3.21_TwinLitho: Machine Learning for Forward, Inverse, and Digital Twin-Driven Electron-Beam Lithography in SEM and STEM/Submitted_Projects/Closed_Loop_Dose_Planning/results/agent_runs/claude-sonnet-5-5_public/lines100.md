TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2205, "Dice": 0.3613, "edge_nm": 0.573, "pattern_present": true, "missed_px": 951, "extra_px": 290, "target_px": 1302, "area_ratio": 0.492, "shift_px": {"sx": 1, "sy": 0}, "iou_after_shift_fix": 0.4923, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.536, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error (about +1 px in x) plus underexposure (area_ratio 0.49). I'll fix the drift first and lower the believed gain a little.
TOOL update_twin_belief({"dx": 3, "gain": 0.85})
  -> {"believed": {"dx": 3, "dy": -1, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.661}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.603, "Dice": 0.7523, "edge_nm": 0.494, "pattern_present": true, "missed_px": 339, "extra_px": 295, "target_px": 1302, "area_ratio": 0.966, "shift_px": {"sx": 1, "sy": 1}, "iou_after_shift_fix": 0.9662, "extra_near_edge_fraction": 0.0, "saturated_px": 98, "mean_dose": 0.661, "believed": {"dx": 3, "dy": -1, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: the remaining error is drift, with a shift of (1, 1). The IoU after a shift fix would be 0.97. I'll set the believed drift to (4, 0) and replan.
TOOL update_twin_belief({"dx": 4, "dy": 0})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.653}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9555, "Dice": 0.9772, "edge_nm": 0.034, "pattern_present": true, "missed_px": 58, "extra_px": 0, "target_px": 1302, "area_ratio": 0.955, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9555, "extra_near_edge_fraction": 0.0, "saturated_px": 8, "mean_dose": 0.653, "believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: the drift is fixed. A mild underexposure remains (area_ratio 0.955, 58 missed pixels, no extra pixels). I'll lower the believed gain to 0.80.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.677}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9846, "Dice": 0.9923, "edge_nm": 0.008, "pattern_present": true, "missed_px": 20, "extra_px": 0, "target_px": 1302, "area_ratio": 0.985, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9846, "extra_near_edge_fraction": 0.0, "saturated_px": 75, "mean_dose": 0.677, "believed": {"dx": 4, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: The IoU is now 0.985, with only 20 pixels missed. More changes could cause overshoot, so I'll stop here.
TOOL finish({"diagnosis": "The first exposure had two errors. The true drift was larger than the nominal belief, and the pattern was underexposed because the true gain was lower than believed (area_ratio 0.49). I raised the believed dx from 2 to 3 and lowered the believed gain to 0.85. A residual shift of (1,1) remained, so I set the drift to (4,0). That removed the shift and raised IoU to 0.956. Lowering the believed gain to 0.80 fixed the last mild underexposure. Final IoU was 0.985 with no extra pixels. The final belief was drift (4,0), gain 0.8 and core 1.1 nm. I used 4 of the 6 exposures."})
  -> {"ok": true}

IoU per exposure: [0.2205, 0.603, 0.9555, 0.9846]
Diagnosis: The first exposure had two errors. The true drift was larger than the nominal belief, and the pattern was underexposed because the true gain was lower than believed (area_ratio 0.49). I raised the believed dx from 2 to 3 and lowered the believed gain to 0.85. A residual shift of (1,1) remained, so I set the drift to (4,0). That removed the shift and raised IoU to 0.956. Lowering the believed gain to 0.80 fixed the last mild underexposure. Final IoU was 0.985 with no extra pixels. The final belief was drift (4,0), gain 0.8 and core 1.1 nm. I used 4 of the 6 exposures.