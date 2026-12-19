TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4733, "Dice": 0.6425, "edge_nm": 0.97, "pattern_present": true, "missed_px": 1019, "extra_px": 301, "target_px": 2205, "area_ratio": 0.674, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.6744, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.856, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error (shift of -1, +1) plus underexposure (area_ratio 0.67). I'll fix the drift first and lower the believed gain a little.
TOOL update_twin_belief({"dx": 1, "dy": 0, "gain": 0.9})
  -> {"believed": {"dx": 1, "dy": 0, "gain": 0.9, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.924}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.7093, "Dice": 0.83, "edge_nm": 0.521, "pattern_present": true, "missed_px": 482, "extra_px": 224, "target_px": 2205, "area_ratio": 0.883, "shift_px": {"sx": -1, "sy": 0}, "iou_after_shift_fix": 0.883, "extra_near_edge_fraction": 0.0, "saturated_px": 430, "mean_dose": 0.924, "believed": {"dx": 1, "dy": 0, "gain": 0.9, "core_nm": 1.1}}
CLAUDE: Diagnosis: there's still a drift error of sx=-1, and the pattern is still slightly thin. I'll set dx to 0 and replan.
TOOL update_twin_belief({"dx": 0})
  -> {"believed": {"dx": 0, "dy": 0, "gain": 0.9, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.916}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.8503, "Dice": 0.9191, "edge_nm": 0.234, "pattern_present": true, "missed_px": 330, "extra_px": 0, "target_px": 2205, "area_ratio": 0.85, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8503, "extra_near_edge_fraction": 0.0, "saturated_px": 300, "mean_dose": 0.916, "believed": {"dx": 0, "dy": 0, "gain": 0.9, "core_nm": 1.1}}
CLAUDE: Diagnosis: the drift is fixed. What's left is underexposure (area_ratio 0.85, no extra pixels), so the true gain is lower than believed. I'll lower the believed gain to 0.8.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 0, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 1.02}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9594, "Dice": 0.9793, "edge_nm": 0.053, "pattern_present": true, "missed_px": 77, "extra_px": 13, "target_px": 2205, "area_ratio": 0.971, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.971, "extra_near_edge_fraction": 0.0, "saturated_px": 523, "mean_dose": 1.02, "believed": {"dx": 0, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Diagnosis: IoU is 0.959. A small residual drift of sy=+1 remains, and the pattern is slightly thin. I'll set dy to 1.
TOOL update_twin_belief({"dy": 1})
  -> {"believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 1.051}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.971, "Dice": 0.9853, "edge_nm": 0.036, "pattern_present": true, "missed_px": 64, "extra_px": 0, "target_px": 2205, "area_ratio": 0.971, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.971, "extra_near_edge_fraction": 0.0, "saturated_px": 728, "mean_dose": 1.051, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.1}}
TOOL update_twin_belief({"core_nm": 1.2})
  -> {"believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.2}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 1.044}
TOOL measure_current_exposure({})
  -> {"exposure_index": 6, "IoU": 0.976, "Dice": 0.9878, "edge_nm": 0.029, "pattern_present": true, "missed_px": 53, "extra_px": 0, "target_px": 2205, "area_ratio": 0.976, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.976, "extra_near_edge_fraction": 0.0, "saturated_px": 1106, "mean_dose": 1.044, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.2}}
TOOL finish({"diagnosis": "Three errors were present. (1) Drift: the true drift was about dx=0, dy=1 px, not the nominal dx=2, dy=-1. I fixed it by adding shift_px to the believed drift over several steps. (2) Gain: the true gain was lower than believed, about 0.8 against 1.0, which showed up as underexposure with area_ratio about 0.67 to 0.85 and no extra pixels. Lowering the believed gain raised the planned dose. (3) Core: the true core was slightly wider, and raising the believed core from 1.1 to 1.2 nm gave a small further gain. IoU rose from 0.473 to 0.976 over 6 exposures. A small residual underexposure of 53 missed pixels remains, which may mean the gain or core could be tuned a little more."})
  -> {"ok": true}

IoU per exposure: [0.4733, 0.7093, 0.8503, 0.9594, 0.971, 0.976]
Diagnosis: Three errors were present. (1) Drift: the true drift was about dx=0, dy=1 px, not the nominal dx=2, dy=-1. I fixed it by adding shift_px to the believed drift over several steps. (2) Gain: the true gain was lower than believed, about 0.8 against 1.0, which showed up as underexposure with area_ratio about 0.67 to 0.85 and no extra pixels. Lowering the believed gain raised the planned dose. (3) Core: the true core was slightly wider, and raising the believed core from 1.1 to 1.2 nm gave a small further gain. IoU rose from 0.473 to 0.976 over 6 exposures. A small residual underexposure of 53 missed pixels remains, which may mean the gain or core could be tuned a little more.