TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 558, "extra_px": 0, "target_px": 558, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 12, "mean_dose": 0.303, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Per the instructions, I'll lower the believed gain and widen the core blur, then replan.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.379}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.1961, "Dice": 0.328, "edge_nm": 0.507, "pattern_present": true, "missed_px": 375, "extra_px": 375, "target_px": 558, "area_ratio": 1.0, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 228, "mean_dose": 0.379, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed now. The pattern is shifted, so I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 4, "dy": 0, "gain": 0.72, "core_nm": 1.1}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.4}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.6166, "Dice": 0.7628, "edge_nm": 0.459, "pattern_present": true, "missed_px": 0, "extra_px": 347, "target_px": 558, "area_ratio": 1.622, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6166, "extra_near_edge_fraction": 0.0, "saturated_px": 15, "mean_dose": 0.4, "believed": {"dx": 4, "dy": 0, "gain": 0.72, "core_nm": 1.1}}
CLAUDE: The drift is fixed, but the pattern is now overexposed: area ratio 1.62 and no missed pixels. I'll calibrate again.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.36}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 558, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 48, "mean_dose": 0.36, "believed": {"dx": 4, "dy": 0, "gain": 0.87, "core_nm": 1.35}}
TOOL finish({"diagnosis": "Exposure 1 developed nothing, so the dose was underexposed. The nominal belief had the wrong gain and drift. I lowered the believed gain and widened the blur, which gave a faint pattern. It was shifted by about (2, 1) px, so the true drift was larger than believed. The first calibration found drift dx=4, dy=0, gain 0.72 and core 1.1 nm. That removed the shift, but the pattern was overexposed (area ratio 1.62, IoU 0.62). The second calibration, using all exposures, found gain 0.87 and core blur 1.35 nm. Replanning with those values gave IoU 1.0 on exposure 4. The causes were drift, then a gain and blur mismatch."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.1961, 0.6166, 1.0]
Diagnosis: Exposure 1 developed nothing, so the dose was underexposed. The nominal belief had the wrong gain and drift. I lowered the believed gain and widened the blur, which gave a faint pattern. It was shifted by about (2, 1) px, so the true drift was larger than believed. The first calibration found drift dx=4, dy=0, gain 0.72 and core 1.1 nm. That removed the shift, but the pattern was overexposed (area ratio 1.62, IoU 0.62). The second calibration, using all exposures, found gain 0.87 and core blur 1.35 nm. Replanning with those values gave IoU 1.0 on exposure 4. The causes were drift, then a gain and blur mismatch.