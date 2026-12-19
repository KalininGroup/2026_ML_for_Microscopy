TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3451, "Dice": 0.5131, "edge_nm": 0.691, "pattern_present": true, "missed_px": 584, "extra_px": 158, "target_px": 975, "area_ratio": 0.563, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.5631, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.503, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Diagnosis: drift error, with some underexposure on top (area_ratio 0.56). I'll fix the drift first. The believed drift becomes dx=4, dy=0.
TOOL update_twin_belief({"dx": 4, "dy": 0})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 1.0, "core_nm": 1.1}}
TOOL replan({})
  -> {"replanned": true, "steps": 30, "mean_dose": 0.57}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.4933, "Dice": 0.6607, "edge_nm": 0.503, "pattern_present": true, "missed_px": 494, "extra_px": 0, "target_px": 975, "area_ratio": 0.493, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.4933, "extra_near_edge_fraction": 0.0, "saturated_px": 41, "mean_dose": 0.57, "believed": {"dx": 4, "dy": 0, "gain": 1.0, "core_nm": 1.1}}
TOOL update_twin_belief({"gain": 0.8})
  -> {"believed": {"dx": 4, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL replan({})
  -> {"replanned": true, "steps": 30, "mean_dose": 0.697}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9548, "Dice": 0.9769, "edge_nm": 0.038, "pattern_present": true, "missed_px": 24, "extra_px": 21, "target_px": 975, "area_ratio": 0.997, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9548, "extra_near_edge_fraction": 0.0, "saturated_px": 179, "mean_dose": 0.697, "believed": {"dx": 4, "dy": 0, "gain": 0.8, "core_nm": 1.1}}
TOOL finish({"diagnosis": "There were two errors. First, a drift error: the true drift was about (4, 0) px, not the nominal (2, -1). The first shift_px was (2, 1), so I set the believed drift to dx=4, dy=0. Second, an underexposure error: the true gain was lower than believed, so the pattern was thin (area_ratio about 0.5) with no extra pixels. Setting the believed gain to 0.8 and replanning raised the dose and fixed it. IoU went from 0.345 to 0.493 to 0.955 over 3 exposures, with area_ratio 0.997 and zero shift. The remaining error is small (24 missed and 21 extra pixels). It is probably a small core-width mismatch. I stopped there."})
  -> {"ok": true}

IoU per exposure: [0.3451, 0.4933, 0.9548]
Diagnosis: There were two errors. First, a drift error: the true drift was about (4, 0) px, not the nominal (2, -1). The first shift_px was (2, 1), so I set the believed drift to dx=4, dy=0. Second, an underexposure error: the true gain was lower than believed, so the pattern was thin (area_ratio about 0.5) with no extra pixels. Setting the believed gain to 0.8 and replanning raised the dose and fixed it. IoU went from 0.345 to 0.493 to 0.955 over 3 exposures, with area_ratio 0.997 and zero shift. The remaining error is small (24 missed and 21 extra pixels). It is probably a small core-width mismatch. I stopped there.