# Changes after the final lock

17 December 2026. `final.lock.json` in this folder records the files as they stood on 16 December. Three files changed afterwards, so their hashes no longer match that lock: `tool118.py`, `app.py` and, by addition, this note. `trust118.py`, the protocol, the signals, the results and `verify.py` are untouched, and `verify.py` still passes.

No result changed. These are guards and wording.

## The bound refuses more inputs

`tool118.bias_bound` now returns `uncalibrated` with a reason in three more cases.

- The apparent shift or the thickness is not a finite number. It used to return a range of NaN.
- The implied Ti shift lies wholly outside the simulated 5 to 20 pm. An apparent 500 pm used to give a range by extrapolation.
- The gain interval reaches zero.

When only part of the range is outside 5 to 20 pm the bound is still given, with `partly_outside_simulated` set and a sentence in the note.

## Sign

The range is computed on the magnitude, as before. `true_pm_signed` now carries the sign of the apparent shift, and the app prints it.

## Oxygen moving against Ti

`oxygen='opposite'` uses the one simulated case where oxygen moves 10 pm against a 10 pm Ti shift. It answers only when the implied range contains 10 pm. The `stays` bound is unchanged, and it now says in `assumes` what it leaves out. At 6.2 nm the opposed gain is 0.25 to 0.40 and the `stays` gain is 0.52 to 0.70, so a wrong assumption about oxygen changes the answer by about a factor of two.

## Focus

Added later on 17 December, after the [defocus series](../convergence-118/README.md) was read. The calibration was rendered with the probe focused on the entrance surface. At 3.1 nm a Ti-only shift reads 0.58 of its size at −4 nm defocus, 0.89 at +4 nm and 1.18 at +8 nm, so the zero-defocus range is not a bound away from focus.

`bias_bound` takes `focus`, with three values.

- `'zero'`, the default: the range as before, with a `focus` sentence that says where it stops holding. Every earlier call returns the same numbers.
- `'within 4 nm'`: answers at 3.1 nm only, for `stays` and `follows`. The gain interval is widened to cover the 95% intervals at −4, −2, 0, +2 and +4 nm, which gives 0.48 to 0.95 for a Ti-only shift and 0.99 to 1.04 for the whole column. The series is at 10 pm and 8 configurations, and nothing between the five settings was simulated.
- `'unknown'`: `uncalibrated`, with the reason.

Both apps offer the setting. In this app the saved simulated scenes default to zero defocus, which is how they were rendered, and every other image defaults to unknown. The simulation tab of the cutoff audit app does not depend on the loaded image and defaults to zero defocus. The [cutoff audit app](../app-118/README.md) now calls this function too, where it used the registered `trust118.bias_bound` before, so the two apps no longer differ.

`boundcheck.py` gives the same counts with the changed file. `boundcheck.json` was left as archived.

## Labels and what they do not mean

The decision strings are unchanged in the code, because `verify.py` checks them. The app now shows them as "Kept by both pipelines", "Dropped by smoothing, scored as a column" and "Dropped or unusable", and the tool returns the same text in `display`.

The tool compares two detector outputs. It does not test whether an image shows atomic columns. [validity.py](validity.py) records what it returns for images that are not lattice images:

| Image | "Trust measurement" | "Re-acquire" | "Reject" |
|---|---:|---:|---:|
| Frame 1 as recorded | 43 | 5 | 0 |
| Frame 1 with contrast inverted | 21 | 94 | 0 |
| Gaussian noise, 256 × 256, three seeds | 24, 31, 36 | 548, 527, 546 | 3, 2, 0 |
| Constant image | 0 | 0 | 0 |

I did not add a validity threshold. Any cutoff on these numbers would be a new classifier fitted to four examples. The app and the tool carry a caveat instead, and both are described as retrospective audit tools for frames already believed to be lattice images.
