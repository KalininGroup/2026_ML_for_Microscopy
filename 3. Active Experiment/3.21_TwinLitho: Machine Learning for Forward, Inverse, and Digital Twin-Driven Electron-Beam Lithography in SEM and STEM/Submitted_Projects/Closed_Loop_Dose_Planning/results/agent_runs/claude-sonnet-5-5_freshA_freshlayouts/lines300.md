TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.241, "Dice": 0.3883, "edge_nm": 0.992, "pattern_present": true, "missed_px": 975, "extra_px": 915, "target_px": 1575, "area_ratio": 0.962, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.9619, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.62, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (3, -1) and IoU after a shift fix is 0.96. I'll set the believed drift to dx=5, dy=-2 and replan.
TOOL update_twin_belief({"dx": 5, "dy": -2})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.697}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.687, "Dice": 0.8145, "edge_nm": 0.367, "pattern_present": true, "missed_px": 493, "extra_px": 0, "target_px": 1575, "area_ratio": 0.687, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.687, "extra_near_edge_fraction": 0.0, "saturated_px": 5, "mean_dose": 0.697, "believed": {"dx": 5, "dy": -2, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure. Drift is fixed (shift is 0,0), but area_ratio is 0.69 and 493 px are missed with no extra pixels. I'll lower the believed gain to 0.85 and replan.
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.747}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9873, "Dice": 0.9936, "edge_nm": 0.008, "pattern_present": true, "missed_px": 20, "extra_px": 0, "target_px": 1575, "area_ratio": 0.987, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9873, "extra_near_edge_fraction": 0.0, "saturated_px": 15, "mean_dose": 0.747, "believed": {"dx": 5, "dy": -2, "gain": 0.85, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. First, a drift error: the true drift was about (5, -2) px, not the nominal (2, -1). The first measurement showed a shift of (3, -1), so I set the believed drift to that and replanned. Second, a gain error: the true gain was lower than believed, which left the pattern underexposed (area_ratio 0.69, 493 px missed, no extra px). I set the believed gain to 0.85 and replanned. IoU went from 0.241 to 0.687 to 0.987 over 3 exposures. Only 20 px were still missed, so I left the core estimate at 1.10 nm and stopped."})
  -> {"ok": true}

IoU per exposure: [0.241, 0.687, 0.9873]
Diagnosis: There were two errors. First, a drift error: the true drift was about (5, -2) px, not the nominal (2, -1). The first measurement showed a shift of (3, -1), so I set the believed drift to that and replanned. Second, a gain error: the true gain was lower than believed, which left the pattern underexposed (area_ratio 0.69, 493 px missed, no extra px). I set the believed gain to 0.85 and replanned. IoU went from 0.241 to 0.687 to 0.987 over 3 exposures. Only 20 px were still missed, so I left the core estimate at 1.10 nm and stopped.