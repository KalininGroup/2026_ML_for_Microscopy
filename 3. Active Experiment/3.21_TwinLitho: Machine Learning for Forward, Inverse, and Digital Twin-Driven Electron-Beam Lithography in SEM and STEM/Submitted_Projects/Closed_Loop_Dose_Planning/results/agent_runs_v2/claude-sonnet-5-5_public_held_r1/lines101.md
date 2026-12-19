TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4687, "Dice": 0.6383, "edge_nm": 1.774, "pattern_present": true, "missed_px": 659, "extra_px": 351, "target_px": 1550, "area_ratio": 0.801, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 0.8013, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.686, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Something developed, but the pattern is shifted and under-sized (drift error plus some underexposure). I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 4, "dy": 0, "gain": 0.84, "core_nm": 1.25}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.823}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9948, "Dice": 0.9974, "edge_nm": 0.003, "pattern_present": true, "missed_px": 8, "extra_px": 0, "target_px": 1550, "area_ratio": 0.995, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9948, "extra_near_edge_fraction": 0.0, "saturated_px": 111, "mean_dose": 0.823, "believed": {"dx": 4, "dy": 0, "gain": 0.84, "core_nm": 1.25}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. The pattern was drifted: the measured shift was about (2, 1) px. It was also underexposed: the gain was about 0.84 and the core blur about 1.25 nm, against nominal 1.0 and 1.10. IoU was 0.469 and area ratio 0.80. Calibrating the twin from that one exposure gave dx=4, dy=0, gain 0.84 and core 1.25 nm. I replanned the dose with those values for 80 steps. The second exposure scored IoU 0.9948, with zero shift, no extra pixels and 8 missed pixels. I stopped there and did not spend more exposures on a speculative change."})
  -> {"ok": true}

IoU per exposure: [0.4687, 0.9948]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. The pattern was drifted: the measured shift was about (2, 1) px. It was also underexposed: the gain was about 0.84 and the core blur about 1.25 nm, against nominal 1.0 and 1.10. IoU was 0.469 and area ratio 0.80. Calibrating the twin from that one exposure gave dx=4, dy=0, gain 0.84 and core 1.25 nm. I replanned the dose with those values for 80 steps. The second exposure scored IoU 0.9948, with zero shift, no extra pixels and 8 missed pixels. I stopped there and did not spend more exposures on a speculative change.