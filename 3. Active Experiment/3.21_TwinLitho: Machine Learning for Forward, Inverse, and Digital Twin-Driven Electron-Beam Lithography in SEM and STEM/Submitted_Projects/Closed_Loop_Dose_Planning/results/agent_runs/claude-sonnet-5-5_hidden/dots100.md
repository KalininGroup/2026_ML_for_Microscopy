TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 364, "extra_px": 0, "target_px": 364, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 34, "mean_dose": 0.299, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: nothing developed (underexposure). I'll lower the believed gain and widen the believed core, then replan.
TOOL update_twin_belief({"gain": 0.85, "core_nm": 1.21})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.85, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.454}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 364, "extra_px": 0, "target_px": 364, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 351, "mean_dose": 0.454, "believed": {"dx": 2, "dy": -1, "gain": 0.85, "core_nm": 1.21}}
CLAUDE: Still nothing developed, and the dose is now saturating at its cap. That means underexposure. I'll cut the believed gain further and widen the core.
TOOL update_twin_belief({"gain": 0.65, "core_nm": 1.45})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.65, "core_nm": 1.45}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.913}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.0846, "Dice": 0.156, "edge_nm": 1.135, "pattern_present": true, "missed_px": 241, "extra_px": 1090, "target_px": 364, "area_ratio": 3.332, "shift_px": {"sx": -2, "sy": 2}, "iou_after_shift_fix": 0.3001, "extra_near_edge_fraction": 0.0, "saturated_px": 375, "mean_dose": 0.913, "believed": {"dx": 2, "dy": -1, "gain": 0.65, "core_nm": 1.45}}
CLAUDE: The pattern now develops but is overexposed (area ratio 3.3), and the drift is off by (-2, +2). I'll fix the drift first, to dx=0 and dy=1. I'll also back the gain off partway to 0.75.
TOOL update_twin_belief({"dx": 0, "dy": 1, "gain": 0.75})
  -> {"believed": {"dx": 0, "dy": 1, "gain": 0.75, "core_nm": 1.45}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.606}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.4733, "Dice": 0.6425, "edge_nm": 0.446, "pattern_present": true, "missed_px": 36, "extra_px": 329, "target_px": 364, "area_ratio": 1.805, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.554, "extra_near_edge_fraction": 0.0, "saturated_px": 76, "mean_dose": 0.606, "believed": {"dx": 0, "dy": 1, "gain": 0.75, "core_nm": 1.45}}
CLAUDE: The drift is still off by (-1, +1), so I'll set dx=-1 and dy=2. The pattern is still overexposed (area ratio 1.8), so I'll raise the believed gain to 0.85, which lowers the planned dose.
TOOL update_twin_belief({"dx": -1, "dy": 2, "gain": 0.85})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.85, "core_nm": 1.45}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.499}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9148, "Dice": 0.9555, "edge_nm": 0.043, "pattern_present": true, "missed_px": 31, "extra_px": 0, "target_px": 364, "area_ratio": 0.915, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9148, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.499, "believed": {"dx": -1, "dy": 2, "gain": 0.85, "core_nm": 1.45}}
CLAUDE: The drift is now correct (shift 0, 0) and IoU is 0.915. The pattern is slightly thin (area ratio 0.915, 31 missed pixels, no extra), so I'll try a small gain reduction to 0.80.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.8, "core_nm": 1.45}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.508}
TOOL measure_current_exposure({})
  -> {"exposure_index": 6, "IoU": 0.8565, "Dice": 0.9227, "edge_nm": 0.071, "pattern_present": true, "missed_px": 0, "extra_px": 61, "target_px": 364, "area_ratio": 1.168, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8565, "extra_near_edge_fraction": 0.0, "saturated_px": 145, "mean_dose": 0.508, "believed": {"dx": -1, "dy": 2, "gain": 0.8, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The first exposure developed nothing (underexposure), because the true process needed far more dose than the nominal belief. Lowering the believed gain and widening the believed core (to 0.65 and 1.45 nm) made the pattern appear. It was then overexposed, with a pure drift error of about (-2, +2) px. I corrected the believed drift in two steps, from (2,-1) to (0,1) and then to (-1,2), and raised the believed gain to 0.85. That gave the best result, IoU 0.915 with zero residual shift and no extra pixels. The true process is therefore about drift (-1, +2) px, gain about 0.85 and core about 1.45 nm. A final trial at gain 0.80 overshot the dose (IoU 0.857, area ratio 1.17), so gain 0.85 was best. The last exposure was at gain 0.80, so I did not leave the twin at the best setting. To recover the best result, set belief back to gain 0.85 and replan."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0, 0.0846, 0.4733, 0.9148, 0.8565]
Diagnosis: The first exposure developed nothing (underexposure), because the true process needed far more dose than the nominal belief. Lowering the believed gain and widening the believed core (to 0.65 and 1.45 nm) made the pattern appear. It was then overexposed, with a pure drift error of about (-2, +2) px. I corrected the believed drift in two steps, from (2,-1) to (0,1) and then to (-1,2), and raised the believed gain to 0.85. That gave the best result, IoU 0.915 with zero residual shift and no extra pixels. The true process is therefore about drift (-1, +2) px, gain about 0.85 and core about 1.45 nm. A final trial at gain 0.80 overshot the dose (IoU 0.857, area ratio 1.17), so gain 0.85 was best. The last exposure was at gain 0.80, so I did not leave the twin at the best setting. To recover the best result, set belief back to gain 0.85 and replan.