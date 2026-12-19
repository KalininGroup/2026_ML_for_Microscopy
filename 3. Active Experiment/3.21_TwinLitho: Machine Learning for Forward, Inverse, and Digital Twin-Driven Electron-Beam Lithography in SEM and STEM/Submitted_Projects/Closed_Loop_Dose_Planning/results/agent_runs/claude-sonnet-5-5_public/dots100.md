TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 364, "extra_px": 0, "target_px": 364, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 34, "mean_dose": 0.299, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: nothing developed (underexposure). I'll lower the believed gain and widen the believed core, then replan.
TOOL update_twin_belief({"gain": 0.85, "core_nm": 1.21})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.85, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.454}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.1851, "Dice": 0.3124, "edge_nm": 0.613, "pattern_present": true, "missed_px": 267, "extra_px": 160, "target_px": 364, "area_ratio": 0.706, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.706, "extra_near_edge_fraction": 0.0, "saturated_px": 351, "mean_dose": 0.454, "believed": {"dx": 2, "dy": -1, "gain": 0.85, "core_nm": 1.21}}
CLAUDE: Diagnosis: drift error. The pattern is displaced by (2, 1), so the true drift is about (4, 0). I'll fix the drift first.
TOOL update_twin_belief({"dx": 4, "dy": 0})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.45}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.7143, "Dice": 0.8333, "edge_nm": 0.174, "pattern_present": true, "missed_px": 104, "extra_px": 0, "target_px": 364, "area_ratio": 0.714, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7143, "extra_near_edge_fraction": 0.0, "saturated_px": 33, "mean_dose": 0.45, "believed": {"dx": 4, "dy": 0, "gain": 0.85, "core_nm": 1.21}}
CLAUDE: Diagnosis: the drift is now fixed. What remains is underexposure (area_ratio 0.71, no extra pixels), so the true gain is lower than believed. I'll lower the believed gain.
TOOL update_twin_belief({"gain": 0.7})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.7, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.547}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.52, "Dice": 0.6842, "edge_nm": 0.478, "pattern_present": true, "missed_px": 0, "extra_px": 336, "target_px": 364, "area_ratio": 1.923, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.52, "extra_near_edge_fraction": 0.0, "saturated_px": 119, "mean_dose": 0.547, "believed": {"dx": 4, "dy": 0, "gain": 0.7, "core_nm": 1.21}}
CLAUDE: Diagnosis: overexposure (area_ratio 1.92). I overcorrected the gain, so I'll set it between the two values.
TOOL update_twin_belief({"gain": 0.78})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.78, "core_nm": 1.21}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.444}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9604, "Dice": 0.9798, "edge_nm": 0.021, "pattern_present": true, "missed_px": 0, "extra_px": 15, "target_px": 364, "area_ratio": 1.041, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9604, "extra_near_edge_fraction": 0.0, "saturated_px": 97, "mean_dose": 0.444, "believed": {"dx": 4, "dy": 0, "gain": 0.78, "core_nm": 1.21}}
TOOL finish({"diagnosis": "The first exposure developed nothing because the nominal plan underexposed the pattern. I lowered the believed gain and widened the believed core, and the pattern then developed but was shifted by (2,1) px. Correcting the believed drift to (4,0) removed the shift (IoU 0.71) and left underexposure. Lowering the believed gain to 0.7 overshot into overexposure (area ratio 1.92). A gain of 0.78 with core 1.21 nm gave IoU 0.96, with no shift and only 15 extra pixels. The true process has drift of about (4,0) px and a gain of about 0.78 relative to nominal. The core estimate of 1.21 nm worked well enough that I did not refine it."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.1851, 0.7143, 0.52, 0.9604]
Diagnosis: The first exposure developed nothing because the nominal plan underexposed the pattern. I lowered the believed gain and widened the believed core, and the pattern then developed but was shifted by (2,1) px. Correcting the believed drift to (4,0) removed the shift (IoU 0.71) and left underexposure. Lowering the believed gain to 0.7 overshot into overexposure (area ratio 1.92). A gain of 0.78 with core 1.21 nm gave IoU 0.96, with no shift and only 15 extra pixels. The true process has drift of about (4,0) px and a gain of about 0.78 relative to nominal. The core estimate of 1.21 nm worked well enough that I did not refine it.