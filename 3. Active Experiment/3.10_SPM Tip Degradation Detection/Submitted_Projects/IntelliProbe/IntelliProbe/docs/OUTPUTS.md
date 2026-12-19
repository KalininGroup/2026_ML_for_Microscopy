# IntelliProbe output reference

## Prediction table

`predictions.csv` records one row for each scan. The organiser manifest supplies scan ID, filename and SHA-256. The remaining fields are:

| Field | Interpretation |
| --- | --- |
| degraded | 1 if an alarm occurred, otherwise 0 |
| predicted_class | 0 clean, 1 gradual blunting, 2 abrupt fracture, 3 double tip, 4 debris pickup |
| onset_line | First alarm crossing, zero-based (0–1023); -1 if no alarm |
| p_deg_max | Maximum common-threshold causal detection score across the scan |
| p_class_0 … p_class_4 | Normalised final five-class probability vector |

An alarm is not moved retrospectively. If there is no alarm, predicted_class is clean even when the independent final argmax is a degradation class. The independent label is included in supplemental evidence only.

## Line evidence

`predictions_evidence/line_scores.csv.gz` contains 1,024 rows per scan, with zero-based line, causal alarm score, common threshold, first alarm flag and five prefix class probabilities. The last prefix vector is replaced by the final ensemble vector at scan completion. The detection threshold is 0.9181191998381129. The common detection score is not a calibrated degradation probability. Earlier prefix probabilities use the local state estimates; the final five-class vector uses the completed scan.

`class_evidence.csv` includes alarm-coupled class name, independent argmax class name, onset and final class probabilities. To regenerate these two tables from completed outputs:

```bash
python src/export_line_evidence.py predictions_lines --out predictions_evidence
```

## Reconstruction and diagnostic arrays

Each NPZ sidecar is self-contained with numeric arrays and text identifiers; read with numpy.load(..., allow_pickle=False). Important fields:

| Field | Meaning |
| --- | --- |
| alarm_score, base_probability, rescue_score | 1024 causal score values |
| frozen_gate_score, cumulative_score | 1024 policy-specific scores (diagnostic) |
| frozen_gate_alarm, cumulative_alarm, cumulative_enabled | Alarm indices and selected policy |
| class_probabilities, final_probability | (1024, 5) prefix vectors and (5,) final ensemble |
| independent_class, predicted_class | Final argmax diagnostic and submitted class ID |
| texture_probability, eight_line_evidence | 128 eight-row texture vectors and native evidence |
| post_onset_lines, post_onset_geometry | Acquired window end indices and inferred parameter arrays after alarm |
| geometry_columns | Names for the nine geometric parameters |
| post_onset_envelope_lines, post_onset_envelope_fully_after_alarm | Reconstruction grid end indices and whether the complete contributing window followed the alarm |
| estimated_tip_envelope_nm | Compatible 19 × 19 tip-contact kernel/envelope, in nanometres |
| estimated_tip_envelope_pitch_nm | Physical lateral sampling of the envelope |
| estimated_tip_tile_iqr_nm | Between-tile interquartile range, a consistency indicator, not a confidence interval |
| estimated_tip_envelope_line, estimated_tip_envelope_method | Selected observation window and reconstruction method |
| estimated_tip_parameters | Median parameter estimate from recent post-alarm windows |
| estimated_tip_parameter_window_range | Range across those windows, not calibrated uncertainty |
| estimated_parametric_kernel_nm | 129 × 129 illustrative contact kernel for applicable classes |
| estimated_parametric_kernel_axial_ambiguity | Whether the orientation is axial rather than directed |

The geometry parameter order is radius_nm, plateau_nm, second_present, separation_nm, cos2angle, sin2angle, offset_nm, secondary_radius_nm, debris_present. Lengths are nanometres. Orientation is axial: one half of atan2(sin2angle, cos2angle), modulo 180 degrees. The presence indicators are continuous estimates, not exact geometric truth. Some acquisition windows include pre-alarm lines; their flags must be retained when interpreting estimates. No tip envelope is required for a clean/no-alarm result. A parametric kernel is not produced for debris pickup; the flexible inferred envelope is the corresponding output.

A compatible envelope cannot uniquely determine the physical probe when the scanned sample lacks sufficient informative structures. The model does not infer a real-time instrument position or issue a perpendicular scan.
