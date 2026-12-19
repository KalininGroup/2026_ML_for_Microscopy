TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0644, "Dice": 0.121, "edge_nm": 1.217, "pattern_present": true, "missed_px": 897, "extra_px": 236, "target_px": 975, "area_ratio": 0.322, "shift_px": {"sx": -2, "sy": 2}, "iou_after_shift_fix": 0.3221, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.503, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
TOOL update_twin_belief({"dx": 0, "dy": 1, "gain": 0.85})
  -> {"believed": {"dx": 0, "dy": 1, "gain": 0.85, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.67}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.4074, "Dice": 0.5789, "edge_nm": 0.59, "pattern_present": true, "missed_px": 566, "extra_px": 29, "target_px": 975, "area_ratio": 0.449, "shift_px": {"sx": -1, "sy": 1}, "iou_after_shift_fix": 0.4492, "extra_near_edge_fraction": 0.0, "saturated_px": 72, "mean_dose": 0.67, "believed": {"dx": 0, "dy": 1, "gain": 0.85, "core_nm": 1.1}}
CLAUDE: Diagnosis: there's still a residual drift of (-1, +1), and the pattern is still underexposed (area_ratio 0.45). I'll set the believed drift to dx=-1, dy=2 and lower the believed gain to 0.7.
TOOL update_twin_belief({"dx": -1, "dy": 2, "gain": 0.7})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.7, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.806}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.8941, "Dice": 0.9441, "edge_nm": 0.109, "pattern_present": true, "missed_px": 4, "extra_px": 111, "target_px": 975, "area_ratio": 1.11, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8941, "extra_near_edge_fraction": 0.0, "saturated_px": 116, "mean_dose": 0.806, "believed": {"dx": -1, "dy": 2, "gain": 0.7, "core_nm": 1.1}}
CLAUDE: Diagnosis: the drift is now corrected, and IoU is 0.894. The pattern is slightly overexposed (area_ratio 1.11), so I'll raise the believed gain a little to 0.76.
TOOL update_twin_belief({"gain": 0.76})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.76, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.688}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.879, "Dice": 0.9356, "edge_nm": 0.102, "pattern_present": true, "missed_px": 118, "extra_px": 0, "target_px": 975, "area_ratio": 0.879, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.879, "extra_near_edge_fraction": 0.0, "saturated_px": 141, "mean_dose": 0.688, "believed": {"dx": -1, "dy": 2, "gain": 0.76, "core_nm": 1.1}}
CLAUDE: Diagnosis: the pattern is now underexposed (area_ratio 0.88), so 0.76 overshot. I'll set the believed gain to 0.73, between the two earlier values.
TOOL update_twin_belief({"gain": 0.73})
  -> {"believed": {"dx": -1, "dy": 2, "gain": 0.73, "core_nm": 1.1}}
TOOL replan({"steps": 40})
  -> {"replanned": true, "steps": 40, "mean_dose": 0.685}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9641, "Dice": 0.9817, "edge_nm": 0.024, "pattern_present": true, "missed_px": 35, "extra_px": 0, "target_px": 975, "area_ratio": 0.964, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9641, "extra_near_edge_fraction": 0.0, "saturated_px": 405, "mean_dose": 0.685, "believed": {"dx": -1, "dy": 2, "gain": 0.73, "core_nm": 1.1}}
CLAUDE: The IoU is 0.964, which is good enough. I'll stop here.
TOOL finish({"diagnosis": "There were two errors. (1) Drift error: the true drift was about (-1, +2) px, not the nominal (+2, -1). I fixed it in two steps from shift_px: first (0, 1), then (-1, 2). (2) Gain error: the true gain was lower than the 1.0 the plan assumed, about 0.73 (underexposure, with area_ratio starting at 0.32). I lowered the believed gain from 1.0 to 0.85, 0.7, 0.76 and finally 0.73. The 0.7 and 0.76 plans bracketed the answer, overexposing and underexposing respectively. After replanning with drift (-1, 2), gain 0.73 and the core left at 1.1 nm, IoU rose from 0.064 to 0.964, with zero shift and no extra pixels. I used 5 of the 6 exposures."})
  -> {"ok": true}

IoU per exposure: [0.0644, 0.4074, 0.8941, 0.879, 0.9641]
Diagnosis: There were two errors. (1) Drift error: the true drift was about (-1, +2) px, not the nominal (+2, -1). I fixed it in two steps from shift_px: first (0, 1), then (-1, 2). (2) Gain error: the true gain was lower than the 1.0 the plan assumed, about 0.73 (underexposure, with area_ratio starting at 0.32). I lowered the believed gain from 1.0 to 0.85, 0.7, 0.76 and finally 0.73. The 0.7 and 0.76 plans bracketed the answer, overexposing and underexposing respectively. After replanning with drift (-1, 2), gain 0.73 and the core left at 1.1 nm, IoU rose from 0.064 to 0.964, with zero shift and no extra pixels. I used 5 of the 6 exposures.