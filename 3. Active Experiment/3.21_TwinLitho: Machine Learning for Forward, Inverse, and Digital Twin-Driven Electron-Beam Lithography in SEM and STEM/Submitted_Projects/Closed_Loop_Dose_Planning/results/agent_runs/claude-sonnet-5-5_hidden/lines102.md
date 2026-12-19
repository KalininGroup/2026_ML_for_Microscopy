TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3094, "Dice": 0.4726, "edge_nm": 1.222, "pattern_present": true, "missed_px": 1267, "extra_px": 686, "target_px": 2142, "area_ratio": 0.729, "shift_px": {"sx": -3, "sy": 2}, "iou_after_shift_fix": 0.7288, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.83, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: the main error is drift. The shift is (-3, +2) and fixing it alone would raise IoU from 0.31 to 0.73. I'll set the believed drift to dx=2-3=-1 and dy=-1+2=1, then replan.
TOOL update_twin_belief({"dx": -1, "dy": 1})
  -> {"believed": {"dx": -1, "dy": 1, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.849}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6797, "Dice": 0.8093, "edge_nm": 0.511, "pattern_present": true, "missed_px": 686, "extra_px": 0, "target_px": 2142, "area_ratio": 0.68, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6797, "extra_near_edge_fraction": 0.0, "saturated_px": 18, "mean_dose": 0.849, "believed": {"dx": -1, "dy": 1, "gain": 1.0, "core_nm": 1.1}}
TOOL update_twin_belief({"gain": 0.85})
  -> {"believed": {"dx": -1, "dy": 1, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.93}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9534, "Dice": 0.9761, "edge_nm": 0.061, "pattern_present": true, "missed_px": 98, "extra_px": 2, "target_px": 2142, "area_ratio": 0.955, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.9552, "extra_near_edge_fraction": 0.0, "saturated_px": 190, "mean_dose": 0.93, "believed": {"dx": -1, "dy": 1, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: IoU is now 0.953. A residual drift of 1 px in y remains, and there's a little underexposure (area_ratio 0.955). I'll correct only the drift, setting dy to 2, and replan.
TOOL update_twin_belief({"dy": 2})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.962}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9673, "Dice": 0.9834, "edge_nm": 0.041, "pattern_present": true, "missed_px": 70, "extra_px": 0, "target_px": 2142, "area_ratio": 0.967, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9673, "extra_near_edge_fraction": 0.0, "saturated_px": 334, "mean_dose": 0.962, "believed": {"dx": -1, "dy": 2, "gain": 0.85, "core_nm": 1.1}}
TOOL update_twin_belief({"core_nm": 1.25})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.85, "core_nm": 1.25}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.956}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.972, "Dice": 0.9858, "edge_nm": 0.033, "pattern_present": true, "missed_px": 60, "extra_px": 0, "target_px": 2142, "area_ratio": 0.972, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.972, "extra_near_edge_fraction": 0.0, "saturated_px": 889, "mean_dose": 0.956, "believed": {"dx": -1, "dy": 2, "gain": 0.85, "core_nm": 1.25}}
TOOL finish({"diagnosis": "The first error was drift. The true drift was about (-1, +2) px, not the nominal (2, -1). The measured shift of (-3, +2) took IoU from 0.31 to a possible 0.73 once corrected. The second error was underexposure from a true gain lower than believed. Setting the believed gain to about 0.85 raised IoU to 0.95. A residual 1 px y-drift (dy 1 to 2) took IoU to 0.967. A slightly wider core (1.25 nm) gave 0.972. The remaining ~60 missed px sit at the dose-saturation limit, so more tuning would add little. I stopped at 5 of 6 exposures."})
  -> {"ok": true}

IoU per exposure: [0.3094, 0.6797, 0.9534, 0.9673, 0.972]
Diagnosis: The first error was drift. The true drift was about (-1, +2) px, not the nominal (2, -1). The measured shift of (-3, +2) took IoU from 0.31 to a possible 0.73 once corrected. The second error was underexposure from a true gain lower than believed. Setting the believed gain to about 0.85 raised IoU to 0.95. A residual 1 px y-drift (dy 1 to 2) took IoU to 0.967. A slightly wider core (1.25 nm) gave 0.972. The remaining ~60 missed px sit at the dose-saturation limit, so more tuning would add little. I stopped at 5 of 6 exposures.