TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 91, "extra_px": 0, "target_px": 91, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 46, "mean_dose": 0.136, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower gain and widen core per instructions.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.154}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.1166, "Dice": 0.2088, "edge_nm": 0.621, "pattern_present": true, "missed_px": 72, "extra_px": 72, "target_px": 91, "area_ratio": 1.0, "shift_px": {"sx": 2, "sy": 1}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 121, "mean_dose": 0.154, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 4, "dy": 0, "gain": 0.72, "core_nm": 1.1}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.151}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.989, "Dice": 0.9945, "edge_nm": 0.007, "pattern_present": true, "missed_px": 1, "extra_px": 0, "target_px": 91, "area_ratio": 0.989, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.989, "extra_near_edge_fraction": 0.0, "saturated_px": 38, "mean_dose": 0.151, "believed": {"dx": 4, "dy": 0, "gain": 0.72, "core_nm": 1.1}}
TOOL finish({"diagnosis": "The first exposure developed nothing, so the dose was underexposed. The nominal belief was wrong on drift and gain. I lowered the gain and widened the core blur by hand, which developed a pattern. That pattern had the right area but was shifted from the target (IoU 0.12). Calibration then fitted drift dx=4, dy=0, gain 0.72 and core 1.10 nm, with no unexplained pixels. Replanning with that belief gave IoU 0.989 with zero shift, and only 1 target pixel was missed. I stopped there and did not spend more exposures on speculative changes."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.1166, 0.989]
Diagnosis: The first exposure developed nothing, so the dose was underexposed. The nominal belief was wrong on drift and gain. I lowered the gain and widened the core blur by hand, which developed a pattern. That pattern had the right area but was shifted from the target (IoU 0.12). Calibration then fitted drift dx=4, dy=0, gain 0.72 and core 1.10 nm, with no unexplained pixels. Replanning with that belief gave IoU 0.989 with zero shift, and only 1 target pixel was missed. I stopped there and did not spend more exposures on speculative changes.