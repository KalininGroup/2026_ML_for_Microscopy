TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.1757, "Dice": 0.2988, "edge_nm": 0.586, "pattern_present": true, "missed_px": 779, "extra_px": 0, "target_px": 945, "area_ratio": 0.176, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.1757, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.397, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: underexposure (area_ratio 0.176, no extra pixels, no shift measurable). I'll lower the believed gain and widen the believed core a little, then replan.
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.488}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.4069, "Dice": 0.5784, "edge_nm": 0.977, "pattern_present": true, "missed_px": 414, "extra_px": 360, "target_px": 945, "area_ratio": 0.943, "shift_px": {"sx": -2, "sy": 1}, "iou_after_shift_fix": 0.9429, "extra_near_edge_fraction": 0.0, "saturated_px": 562, "mean_dose": 0.488, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error. The shift is (-2, +1), and IoU after the shift fix is 0.94. I'll set the believed drift to dx=0, dy=0 and replan.
TOOL update_twin_belief({"dx": 0, "dy": 0})
  -> {"believed": {"dx": 0, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.506}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.5788, "Dice": 0.7332, "edge_nm": 0.506, "pattern_present": true, "missed_px": 398, "extra_px": 0, "target_px": 945, "area_ratio": 0.579, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.5788, "extra_near_edge_fraction": 0.0, "saturated_px": 13, "mean_dose": 0.506, "believed": {"dx": 0, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
CLAUDE: Drift is fixed. The remaining error is underexposure (area_ratio 0.58, 398 missed, 0 extra), so the true gain is lower than believed. I'll lower the believed gain to 0.65.
TOOL update_twin_belief({"gain": 0.65})
  -> {"believed": {"dx": 0, "dy": 0, "gain": 0.65, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.634}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.707, "Dice": 0.8284, "edge_nm": 0.479, "pattern_present": true, "missed_px": 16, "extra_px": 369, "target_px": 945, "area_ratio": 1.374, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.7267, "extra_near_edge_fraction": 0.0, "saturated_px": 132, "mean_dose": 0.634, "believed": {"dx": 0, "dy": 0, "gain": 0.65, "core_nm": 1.1}}
CLAUDE: Diagnosis: overexposure (area_ratio 1.37) plus a small drift error of sy=+1. The true gain sits between 0.65 and 0.8, so I'll set it to 0.72 and set dy to 1.
TOOL update_twin_belief({"gain": 0.72, "dy": 1})
  -> {"believed": {"dx": 0, "dy": 1, "gain": 0.72, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.531}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9651, "Dice": 0.9822, "edge_nm": 0.031, "pattern_present": true, "missed_px": 33, "extra_px": 0, "target_px": 945, "area_ratio": 0.965, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9651, "extra_near_edge_fraction": 0.0, "saturated_px": 175, "mean_dose": 0.531, "believed": {"dx": 0, "dy": 1, "gain": 0.72, "core_nm": 1.1}}
CLAUDE: IoU is 0.965 with no shift left. The gain is probably slightly high, but another exposure is unlikely to improve it much, so I'll stop here.
TOOL finish({"diagnosis": "The initial plan was underexposed because the true gain was lower than the nominal 1.0 (area_ratio 0.18). After lowering the believed gain to 0.8, a drift error showed up: shift (-2,+1), which I fixed with believed drift (0,0). The remaining error was still underexposure, so I lowered the gain to 0.65, which overshot into overexposure with a residual sy=+1 drift. The final belief was drift (0,+1), gain 0.72, core 1.1 nm, which reached IoU 0.965 with no residual shift. The true gain is about 0.7. The core width was never changed."})
  -> {"ok": true}

IoU per exposure: [0.1757, 0.4069, 0.5788, 0.707, 0.9651]
Diagnosis: The initial plan was underexposed because the true gain was lower than the nominal 1.0 (area_ratio 0.18). After lowering the believed gain to 0.8, a drift error showed up: shift (-2,+1), which I fixed with believed drift (0,0). The remaining error was still underexposure, so I lowered the gain to 0.65, which overshot into overexposure with a residual sy=+1 drift. The final belief was drift (0,+1), gain 0.72, core 1.1 nm, which reached IoU 0.965 with no residual shift. The true gain is about 0.7. The core width was never changed.