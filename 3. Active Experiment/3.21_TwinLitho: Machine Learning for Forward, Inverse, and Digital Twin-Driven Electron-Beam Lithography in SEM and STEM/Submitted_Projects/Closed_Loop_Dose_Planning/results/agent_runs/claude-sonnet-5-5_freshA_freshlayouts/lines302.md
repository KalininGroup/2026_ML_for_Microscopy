TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4253, "Dice": 0.5968, "edge_nm": 2.026, "pattern_present": true, "missed_px": 848, "extra_px": 560, "target_px": 1890, "area_ratio": 0.848, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.8476, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.749, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (3, -1) and IoU after the shift fix is 0.85. The new believed drift is (5, -2).
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.809}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.7175, "Dice": 0.8355, "edge_nm": 1.203, "pattern_present": true, "missed_px": 534, "extra_px": 0, "target_px": 1890, "area_ratio": 0.717, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7175, "extra_near_edge_fraction": 0.0, "saturated_px": 121, "mean_dose": 0.809, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure. Drift is fixed, but area_ratio is 0.72 with 534 missed pixels and no extra pixels. The true gain is probably lower than believed, so I'm lowering the believed gain to 0.85.
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.94}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9894, "Dice": 0.9947, "edge_nm": 0.007, "pattern_present": true, "missed_px": 20, "extra_px": 0, "target_px": 1890, "area_ratio": 0.989, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9894, "extra_near_edge_fraction": 0.0, "saturated_px": 296, "mean_dose": 0.94, "believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL finish({"diagnosis": "Two errors. First, a drift error: the true drift was about (5, -2) px against the nominal (2, -1), and the measured shift of (3, -1) gave the correction. Second, a gain error: the true gain was lower than the 1.0 believed, which showed as underexposure (area_ratio 0.72, no extra pixels, no shift). Setting the believed drift to (5, -2) and the believed gain to 0.85, then replanning, raised IoU from 0.425 to 0.989. Core width was left at 1.1 nm. I stopped there because IoU is near its ceiling."})
  -> {"ok": true}

IoU per exposure: [0.4253, 0.7175, 0.9894]
Diagnosis: Two errors. First, a drift error: the true drift was about (5, -2) px against the nominal (2, -1), and the measured shift of (3, -1) gave the correction. Second, a gain error: the true gain was lower than the 1.0 believed, which showed as underexposure (area_ratio 0.72, no extra pixels, no shift). Setting the believed drift to (5, -2) and the believed gain to 0.85, then replanning, raised IoU from 0.425 to 0.989. Core width was left at 1.1 nm. I stopped there because IoU is near its ceiling.