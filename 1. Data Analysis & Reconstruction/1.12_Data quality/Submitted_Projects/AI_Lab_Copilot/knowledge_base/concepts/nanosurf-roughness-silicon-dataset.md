# Nanosurf "Roughness silicon" dataset (challenge 1.12)

Updated: 2026-12-15. Source: read-only exploration by an Opus subagent on PC 2, 2026-12-15 about 14:20.
Tags: **[M]** measured by the agent's scripts, **[D]** read from file metadata, **[G]** guess. The coordinating
session looked at one detail figure (`detail_Bob_C_22.png`) and found it consistent with the report; the numbers
were not recomputed independently. The data is outside the repo (40 `.nhf` files, 861 MB; path per PC in
`CLAUDE.local.md`). Scripts, figures and per-file tables of the exploration are kept outside the repo on PC 2 in a
folder `si_look` next to the other external data (`nhf_io.py` is the loader; `si_stats.csv` has one row per file).

## What it is
- Four sessions named Albert, Bob, Clara, Diana, on four days (2025-11-07 to 2025-11-14), each with its own
  cantilever calibration (probably four cantilevers [G]). Bob has two runs on consecutive days (numbers 1-8 and
  19-26; 9-18 are missing). [D]
- The number is the acquisition order [M]. The file letter A/B/C is **not** the position and not a grade: the true
  position is the metadata `item_name` (three positions per session, offsets (0,0), (+2,+3) and (-2,-3) um), and
  the file letter equals the next scan's `item_name` in 35 of 36 cases, probably an off-by-one naming error [M/G].
- Same in all files [D]: WaveMode (off-resonance mode, 10 kHz) in air; 1 x 1 um, 500 x 500 px, 2 nm/px; scan angle
  45 deg; line rate 2 Hz; gains P = 0, I = 21000, D = 0; probe WM0.3PTD with nominal 10 nm tip radius.
- Different per session [D]: setpoint (4.0, 5.4, 7.6, 7.6 mV), WaveMode amplitude (30 to 94 mV), probe
  calibration. They change together, so their effects cannot be separated.
- No labels, no quality ranking, no free-text comments. [D]

## File layout and loading [D, recipe tested by the agent]
- HDF5, readable with h5py. `group_0000` is the image; `subgroup_0000` is forward, `subgroup_0001` backward, each
  500 x 500 stored flat. One frame per file.
- Channels per direction: `dataset_0000` deflection (V); `0002/0004/0006` X/Y/Z position sensors (m);
  `0012` Z-controller input (V), so error = value - `z_ctrl_setpoint_value`; `0014` Z-controller PID out (m);
  `0018` topography (float64, metres; bit-identical to PID out [M]).
- int32 channels: value = raw x `signal_calibration_max` / 2147483647. Row 0 is the first line recorded. Backward is
  stored in the same column order as forward (no flip needed) [M].

```python
with h5py.File(p, "r") as f:
    s = f["group_0000/subgroup_0000"]            # 0001 = backward
    ny, nx = (int(v) for v in s.attrs["rect_axis_size"])
    z = s["dataset_0018"][()].reshape(ny, nx)    # topography, m
    d = s["dataset_0012"]                        # Z-controller input
    e = (d[()].reshape(ny, nx) * d.attrs["signal_calibration_max"] / 2147483647
         - f["group_0000"].attrs["z_ctrl_setpoint_value"])
```

## Numbers per session [M]
After removing a plane and each line's mean; trace/retrace compared after the best integer shift; sigma = trace-
retrace difference / sqrt(2).

| Session | Sq pm | Trace/retrace corr | Trace-retrace diff pm | Sq / sigma | Adjacent-line diff pm | Error RMS nm |
|---|---|---|---|---|---|---|
| Albert (8) | 179-183 | 0.82-0.87 | 93-109 | 2.4-2.8 | 138-147 | 0.23 |
| Bob 1-8 | 173-177 | 0.89 | 80-84 | 3.0 | 131-136 | 0.20 |
| Bob 19-26 | 173-175 | 0.87-0.89 | 81-89 | 2.8-3.0 | 135-138 | 0.20 |
| Diana (8) | 217-224 | 0.92-0.93 | 83-90 | 3.5-3.7 | 164-174 | 0.20 |
| Clara (8) | 190-197 | 0.84-0.87 | 102-110 | 2.5-2.7 | 146-150 | 0.17 |

- In all 40 files the roughness is only 2.4 to 3.7 times the trace/retrace noise: the challenge's premise holds.
- Best by these numbers: Diana_B_3, Diana_A_1, Diana_A_2. Worst: Albert_B_3 (horizontal streaks), Albert_C_6,
  Albert_A_2.
- Within a session Sq varies by less than 3 %; no visible tip degradation, no doubled features.

## What the images show [M, figures looked at by the agent]
- Granular, isotropic texture with a correlation length of 3-4 px (6-8 nm), close to the nominal tip radius.
- The topography spectrum meets the trace-retrace difference spectrum at about 6 nm wavelength: finer detail cannot
  be told apart from noise.
- The fast-axis spectrum never flattens into a white plateau (it keeps falling towards Nyquist), so a noise-floor
  fit has nothing to fit.
- Without per-line levelling all files show line-offset jumps of 0.5-1 nm, larger than the roughness itself.
- Adjacent lines differ more than trace and retrace do: an even/odd-line split mixes in real topography, trace
  against retrace is the true repeat.
- Bob_C_22, Bob_C_23 and Bob_C_26 have periodic slow-axis stripes at 0.22-0.23 Hz (about 9 lines); a small bump at
  40-52 Hz in Bob's trace-retrace difference may be mains [G].
- Repeated scans of the same area exist (2-3 per position; Bob has revisits 26 min apart) with a drift of 20-80 nm
  between repeats.

## What the dataset supports
- Yes: the noise part of the score on real repeat pairs (trace/retrace within a file, frame pairs after drift
  registration); stability of the score across repeats; comparison between sessions; drift measurement; a real
  example of periodic interference (Bob_C_22).
- No: validating the feedback, gain, speed or tip-degradation parts. There is no gain, speed or size sweep, no tip
  change within a session, and no labels. Those parts need the simulator.

## Consequences for the plan (inferred)
- All three ranked metric candidates are computable: forward and backward topography, the error channel and the
  Z sensor are in every file.
- Rule out on this data: even/odd-line splits and PSD noise-floor fits.
- Per-line levelling removes the largest disturbance (line offsets). The score needs a separate part for it, or it
  never sees the dominant defect.
- The mode is WaveMode, not contact mode; `afm_sim` models a contact-mode loop. Calibrate the simulator's rough-
  silicon class to this data instead of matching the mode: Sq about 0.18-0.22 nm, correlation length 6-8 nm,
  2 nm/px, 500 px, 2 Hz, trace/retrace sigma 60-75 pm, line jumps 0.5-1 nm, error RMS about 0.2 nm.
- Ask Nanosurf (contacts in the challenge text): what the names and letters mean, whether a quality ranking or
  parameter sweeps exist, which instrument was used, and why the scan angle is 45 deg.

## Not determined
Exact pixel dwell time (overscan), so frequencies in Hz carry about 10 %; whether the four sessions used different
cantilevers; the instrument model; what the letters were meant to encode; sub-pixel trace/retrace misregistration
was not corrected and inflates the difference slightly.
