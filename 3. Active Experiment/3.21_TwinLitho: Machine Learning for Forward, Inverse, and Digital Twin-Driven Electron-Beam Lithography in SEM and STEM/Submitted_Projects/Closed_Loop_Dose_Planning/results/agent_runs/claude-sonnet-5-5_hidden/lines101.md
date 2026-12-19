TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3209, "Dice": 0.4859, "edge_nm": 2.165, "pattern_present": true, "missed_px": 887, "extra_px": 516, "target_px": 1550, "area_ratio": 0.761, "shift_px": {"sx": -3, "sy": 2}, "iou_after_shift_fix": 0.7606, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.686, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (-3, +2), so the true drift is about (-1, 1). I'll fix the drift first.
TOOL update_twin_belief({"dx": -1, "dy": 1})
  -> {"believed": {"dx": -1, "dy": 1, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.755}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.5768, "Dice": 0.7316, "edge_nm": 1.461, "pattern_present": true, "missed_px": 656, "extra_px": 0, "target_px": 1550, "area_ratio": 0.577, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.5768, "extra_near_edge_fraction": 0.0, "saturated_px": 11, "mean_dose": 0.755, "believed": {"dx": -1, "dy": 1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure. The drift is now fixed, but area_ratio is 0.58 with no extra pixels. The true gain is probably lower than believed, so I'll lower the believed gain.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": -1, "dy": 1, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.852}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.8063, "Dice": 0.8928, "edge_nm": 1.042, "pattern_present": true, "missed_px": 293, "extra_px": 9, "target_px": 1550, "area_ratio": 0.817, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.8168, "extra_near_edge_fraction": 0.0, "saturated_px": 173, "mean_dose": 0.852, "believed": {"dx": -1, "dy": 1, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Diagnosis: still underexposed (area_ratio 0.82), plus a residual drift of sy=+1. I'll set dy to 2 and lower the gain a little more.
TOOL update_twin_belief({"dy": 2, "gain": 0.7})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.7, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.955}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.8041, "Dice": 0.8914, "edge_nm": 0.285, "pattern_present": true, "missed_px": 23, "extra_px": 349, "target_px": 1550, "area_ratio": 1.21, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8041, "extra_near_edge_fraction": 0.0, "saturated_px": 298, "mean_dose": 0.955, "believed": {"dx": -1, "dy": 2, "gain": 0.7, "core_nm": 1.1}}
CLAUDE: Diagnosis: overexposure now (area_ratio 1.21), and the drift is fixed. The true gain sits between 0.7 and 0.8, so I'll try 0.75.
TOOL update_twin_belief({"gain": 0.75})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.75, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.883}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.8323, "Dice": 0.9085, "edge_nm": 1.006, "pattern_present": true, "missed_px": 260, "extra_px": 0, "target_px": 1550, "area_ratio": 0.832, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8323, "extra_near_edge_fraction": 0.0, "saturated_px": 323, "mean_dose": 0.883, "believed": {"dx": -1, "dy": 2, "gain": 0.75, "core_nm": 1.1}}
CLAUDE: Diagnosis: still underexposed, with many saturated pixels and no extra pixels. That fits a core wider than believed, so I'll raise core_nm and keep the gain.
TOOL update_twin_belief({"core_nm": 1.4})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.75, "core_nm": 1.4}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.929}
TOOL measure_current_exposure({})
  -> {"exposure_index": 6, "IoU": 0.8554, "Dice": 0.9221, "edge_nm": 0.202, "pattern_present": true, "missed_px": 0, "extra_px": 262, "target_px": 1550, "area_ratio": 1.169, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8554, "extra_near_edge_fraction": 0.0, "saturated_px": 679, "mean_dose": 0.929, "believed": {"dx": -1, "dy": 2, "gain": 0.75, "core_nm": 1.4}}
CLAUDE: Budget used up. Best IoU is 0.855, from the last exposure.
TOOL finish({"diagnosis": "Three errors were stacked. (1) Drift error: the nominal drift (2,-1) was wrong. Shift (-3,+2) corrected it to about (-1,1), and a later residual sy=+1 moved it to (-1,2). That took IoU from 0.32 to about 0.58. (2) Gain error: the true gain was lower than 1.0, so the pattern was underexposed. A believed gain of about 0.75 (0.7 overexposed, 0.8 underexposed) moved IoU to about 0.83. (3) Core error: the many saturated pixels with missed area suggest a wider true core. Raising the believed core to 1.4 nm left no missed pixels and raised IoU to 0.855, but it now overexposes (area_ratio 1.17, 262 extra pixels). The next step would be to settle on a core of about 1.25-1.3 nm with a gain of about 0.75-0.8, but the exposure budget is used up. Final IoU 0.855."})
  -> {"ok": true}

IoU per exposure: [0.3209, 0.5768, 0.8063, 0.8041, 0.8323, 0.8554]
Diagnosis: Three errors were stacked. (1) Drift error: the nominal drift (2,-1) was wrong. Shift (-3,+2) corrected it to about (-1,1), and a later residual sy=+1 moved it to (-1,2). That took IoU from 0.32 to about 0.58. (2) Gain error: the true gain was lower than 1.0, so the pattern was underexposed. A believed gain of about 0.75 (0.7 overexposed, 0.8 underexposed) moved IoU to about 0.83. (3) Core error: the many saturated pixels with missed area suggest a wider true core. Raising the believed core to 1.4 nm left no missed pixels and raised IoU to 0.855, but it now overexposes (area_ratio 1.17, 262 extra pixels). The next step would be to settle on a core of about 1.25-1.3 nm with a gain of about 0.75-0.8, but the exposure budget is used up. Final IoU 0.855.