# SPARE Pattern 1 (v11)

`python run.py --inputs /path/to/inputs.json --output prediction.zip` (NumPy only)

Recommended submission: declare 1 frame only, `500 V = 1` and no `1 kV` frames.
The code works with any declared mix without changes.

## Method
1. Fuse the declared frames by inverse noise variance.
2. Fit offset, stripe frequency/phase/amplitude (extra harmonics only when supported) and
   axis-aligned elliptical Gaussian defects by least squares. Defects are added one at a time
   by matched filter.
3. Guarded generator priors: a defect may use the learned template shape/centre/amplitude,
   and the stripe may use the learned base/contrast/period with free phase. Each prior is
   accepted only when a chi-square test shows that the frame agrees with it; otherwise the
   parameters stay free. A mismatch therefore does not force the template.
4. Fields the model cannot explain fall back to the previous (v6) pipeline in `fallback.py`.

## Validation and limits
Checked on the public field with all 6 x 500 V and 5 x 1 kV frames:
- A single 500 V frame gives SSIM 0.999918-0.999993 against the clean template estimate.
- The defect is reported at (44, 40) on every frame, with exact template Dice = 1.000.
- Synthetic checks covered different centres, multiple defects, different amplitudes and
  shapes, horizontal stripes, changed stripe parameters, and defect-free fields. Unsupported
  templates are rejected by the chi-square test.
Weak spots: very low-contrast defects can be missed, rotated defects are only approximated,
and non-Gaussian shapes are fitted as free axis-aligned blobs or handled by `fallback.py`.

## Models used
Claude Sonnet 5.5 (development of v10). Freebuff coding agent (v11 template tuning).
No trained neural network is included; inference uses only the declared frame(s).
