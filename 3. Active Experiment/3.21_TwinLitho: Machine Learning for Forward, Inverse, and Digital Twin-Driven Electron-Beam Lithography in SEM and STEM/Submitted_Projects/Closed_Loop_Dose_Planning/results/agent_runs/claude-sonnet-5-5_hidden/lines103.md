TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 558, "extra_px": 0, "target_px": 558, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 12, "mean_dose": 0.303, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (pattern_present is false), so the dose is too low. I'll lower the believed gain by about 15% and widen the core by about 10%, then replan.
TOOL update_twin_belief({"gain": 0.85, "core_nm": 1.21})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.85, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.389}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.0, "Dice": 0.0, "edge_nm": 1.317, "pattern_present": true, "missed_px": 558, "extra_px": 143, "target_px": 558, "area_ratio": 0.256, "shift_px": {"sx": -2, "sy": 0}, "iou_after_shift_fix": 0.2563, "extra_near_edge_fraction": 0.0, "saturated_px": 224, "mean_dose": 0.389, "believed": {"dx": 2, "dy": -1, "gain": 0.85, "core_nm": 1.21}}
CLAUDE: The error is drift plus underexposure. The shift is (-2, 0), so the believed drift becomes dx=0, dy=-1. The area ratio is only 0.26, so I'll also lower the believed gain to 0.7.
TOOL update_twin_belief({"dx": 0, "dy": -1, "gain": 0.7})
  -> {"believed": {"dx": 0, "dy": -1, "gain": 0.7, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.551}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.557, "Dice": 0.7154, "edge_nm": 0.532, "pattern_present": true, "missed_px": 30, "extra_px": 390, "target_px": 558, "area_ratio": 1.645, "shift_px": {"sx": -1, "sy": 3}, "iou_after_shift_fix": 0.6078, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.551, "believed": {"dx": 0, "dy": -1, "gain": 0.7, "core_nm": 1.21}}
CLAUDE: This is overexposure (area ratio 1.65) and residual drift of (-1, +3). I'll set the believed drift to dx=-1, dy=2 and raise the believed gain to 0.8.
TOOL update_twin_belief({"dx": -1, "dy": 2, "gain": 0.8})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.8, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.433}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9462, "Dice": 0.9724, "edge_nm": 0.027, "pattern_present": true, "missed_px": 30, "extra_px": 0, "target_px": 558, "area_ratio": 0.946, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9462, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.433, "believed": {"dx": -1, "dy": 2, "gain": 0.8, "core_nm": 1.21}}
CLAUDE: IoU is 0.946 with no shift left. The remaining error is slight underexposure (area ratio 0.946, 30 missed pixels, no extra). I'll lower the believed gain a little to 0.76.
TOOL update_twin_belief({"gain": 0.76})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.76, "core_nm": 1.21}}
TOOL replan({"steps": 30})
  -> {"replanned": true, "steps": 30, "mean_dose": 0.423}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9677, "Dice": 0.9836, "edge_nm": 0.016, "pattern_present": true, "missed_px": 18, "extra_px": 0, "target_px": 558, "area_ratio": 0.968, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9677, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.423, "believed": {"dx": -1, "dy": 2, "gain": 0.76, "core_nm": 1.21}}
TOOL finish({"diagnosis": "The first exposure was underexposed so badly that nothing developed (true gain below 1.0). I lowered the believed gain and widened the believed core, and a pattern appeared. It then showed a drift error: the true drift was about dx=-1, dy=+2 px, not the nominal (2, -1). After the drift correction the believed gain came to about 0.76, and the pattern was slightly underexposed with no extra pixels. Final IoU was 0.968 (Dice 0.984) with zero shift, after 5 of 6 exposures. The core width stayed at 1.21 nm and was not tuned separately."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.0, 0.557, 0.9462, 0.9677]
Diagnosis: The first exposure was underexposed so badly that nothing developed (true gain below 1.0). I lowered the believed gain and widened the believed core, and a pattern appeared. It then showed a drift error: the true drift was about dx=-1, dy=+2 px, not the nominal (2, -1). After the drift correction the believed gain came to about 0.76, and the pattern was slightly underexposed with no extra pixels. Final IoU was 0.968 (Dice 0.984) with zero shift, after 5 of 6 exposures. The core width stayed at 1.21 nm and was not tuned separately.