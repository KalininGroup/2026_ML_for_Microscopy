TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3898, "Dice": 0.5609, "edge_nm": 1.373, "pattern_present": true, "missed_px": 985, "extra_px": 925, "target_px": 2205, "area_ratio": 0.973, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.9728, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.856, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (3, -1), and fixing it alone should raise IoU to about 0.97. I'll set the believed drift to dx=5, dy=-2.
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.86}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.7508, "Dice": 0.8577, "edge_nm": 0.441, "pattern_present": true, "missed_px": 391, "extra_px": 211, "target_px": 2205, "area_ratio": 0.918, "shift_px": {"sx": 1, "sy": 0}, "iou_after_shift_fix": 0.8709, "extra_near_edge_fraction": 0.0, "saturated_px": 17, "mean_dose": 0.86, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: there is still a residual drift of (1, 0), plus a mild underexposure (area_ratio 0.92). I'll fix the drift first and set dx=6.
TOOL update_twin_belief({"dx": 6})
  -> {"believed": {"dx": 6, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.798}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.7293, "Dice": 0.8434, "edge_nm": 0.484, "pattern_present": true, "missed_px": 430, "extra_px": 229, "target_px": 2205, "area_ratio": 0.909, "shift_px": {"sx": -1, "sy": 0}, "iou_after_shift_fix": 0.9088, "extra_near_edge_fraction": 0.0, "saturated_px": 8, "mean_dose": 0.798, "believed": {"dx": 6, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL update_twin_belief({"dx": 5, "gain": 0.9})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.1}}
TOOL replan({"steps": 50})
  -> {"replanned": true, "steps": 50, "mean_dose": 0.917}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9909, "Dice": 0.9954, "edge_nm": 0.007, "pattern_present": true, "missed_px": 20, "extra_px": 0, "target_px": 2205, "area_ratio": 0.991, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9909, "extra_near_edge_fraction": 0.0, "saturated_px": 72, "mean_dose": 0.917, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. The first was drift: the true drift was about (5, -2) px, not the nominal (2, -1). The second was gain: the true gain was about 0.9, not 1.0, which left the pattern underexposed (area_ratio about 0.91). I corrected the believed drift to dx=5, dy=-2 and lowered the believed gain to 0.9, then replanned. IoU went from 0.39 to 0.991 with zero residual shift. An earlier try at dx=6 overshot the drift, and the gain correction fixed the remaining error. The core estimate of 1.1 nm was left unchanged."})
  -> {"ok": true}

IoU per exposure: [0.3898, 0.7508, 0.7293, 0.9909]
Diagnosis: There were two errors. The first was drift: the true drift was about (5, -2) px, not the nominal (2, -1). The second was gain: the true gain was about 0.9, not 1.0, which left the pattern underexposed (area_ratio about 0.91). I corrected the believed drift to dx=5, dy=-2 and lowered the believed gain to 0.9, then replanned. IoU went from 0.39 to 0.991 with zero residual shift. An earlier try at dx=6 overshot the drift, and the gain correction fixed the remaining error. The core estimate of 1.1 nm was left unchanged.