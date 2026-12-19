# TEM-view physics audit (challenge 3.9): where the Ronchigram differs from a real column, and what each difference does to alignment scores

**Team:** Vadim Pascua - UW Chemistry, Raftery Lab; Batool Mutawe - UW Applied Mathematics
**Twin version:** TEM-view-hackathon-2026 at 8cc3755, the version `evaluate.py` scores (findings first found on TEM-view 54f8bba)
**Reproduce findings 1-5:** `PYTHONUTF8=1 uv run python audit/repro.py` (about a minute; rerun Dec 16 on 8cc3755, output in `audit/repro_output.txt`)

We found these while building a Ronchigram-based corrector for challenge 3.8 (main entry, `summary.md`). Each finding comes with a measurement of what it does to an alignment method, a script that reproduces it, and a suggested change.

**The one that matters most (finding 3).** The twin's Ronchigram treats the gun as a point source, though its STEM images already use the profile's source size. With that same source size applied (our fork, matching our simulator to r = 1.00000), our own leaderboard corrector aligns 10, 6 and 0 of 10 official seeds at ~0, 1 and 2 A, while a 4D-scan tuner aligns 10 of 10 at 1 and 2 A (`align/results/twinfork_final.txt`). A method tuned on the point-source Ronchigram can look solved and fail on the instrument the profile describes.

**The one we chose not to use (finding 1).** One fixed film on every seed gives every Ronchigram method the same leftover offset; learning it would add about 7 leaderboard points and transfer to no microscope. We measured it and left it out.

| # | Finding | Twin gives | A real column gives | What it changes |
|---|---|---|---|---|
| 1 | One amorphous film for every episode and every specimen area | correlation 1.000 after `fresh_specimen()` | an independent film, correlation ~0 | same offset on every seed, worth ~7 points if learned |
| 2 | The stage does not move the film | correlation 1.000 after a 500 x 500 nm move | ~0 | stage-based calibration and area averaging can't be tested |
| 3 | The Ronchigram treats the gun as a point source (source size and energy spread unused) | identical images at 0.05 A / 0.3 eV and 5 A / 1.2 eV | speckle and Thon rings washed out at 5 A | our entry: 10 / 6 / 0 of 10 seeds at ~0 / 1 / 2 A |
| 4 | No shot noise in the Ronchigram | two acquisitions identical to the bit | Poisson noise at the set dose | ring loop 99.1 to 88-96 at 5 counts/px |
| 5 | The probe lives in a 99 A periodic box | Ronchigram repeats every 86 px at 300 nm defocus (predicted 86.7) | no repeat | 300-400 nm methods unusable; Sawada 80.6 vs 56.6 without the box |
| 6 | Challenge 1 scores Cc and dE separately; the data fix only their product | one focal spread for every (Cc, dE) on a curve | an acquisition that sees dE alone (EELS zero-loss) | two of 11 scored fields can't both be recovered |

## 1. One fixed film

`Ronch.film()` in `js/techniques.js` always builds the phase screen from `mulberry32(99)`. Every corrector episode, every seed and every specimen area shows the same speckle. A submission could store that film (or a template made from a twin Ronchigram) and fit aberrations by matching it, which works on the leaderboard and nowhere else. We did not use it: all our development used random films from our own copy of the simulator, and the rules we followed are in `align/NOTES.md`.

How much it matters: it rewards memorizing the specimen. Our own submission scored 76.5 on the twin's film against 40.1 on random films with the same method and budget (exp08, exp09), so even an honest method looks better on the twin than it will on a new film.

Suggested change: seed the film from the episode seed and the stage position, e.g. `mulberry32(hash(seed, round(stage / 10 nm)))`.

The fixed film also caps an honest corrector and rewards memorizing the offset (exp44-45, Dec 16). Our leaderboard corrector stops on every held-out seed (101-120) with coma 11-12 nm and three-fold 34-35 nm left, at the same displacement in the corrector frame on every seed, and more images don't move it (60 images: 91.8, 148 images: 90.7). Nudging the corrector by that fixed offset brings coma to 3 nm and three-fold to 6-7 nm, worth about 7 points per seed. The offset is the twin's film, not the method: in our simulator the same corrector on the seed-99 film leaves the same vector on every draw (coma (-83, 79) A, three-fold (198, -289) A, spread 1-2 A), while on a fresh random film per draw the leftover is random (mean (32, 16) and (-86, -17) A, spread 50-230 A). Every Ronchigram estimator has a small film-texture bias; one film makes it identical across seeds, so a constant learned on any seeds scores about 98 on the leaderboard and transfers to no real column. We did not apply it. With a per-episode film the bias would average out across seeds instead of adding up.

## 2. The stage does not move the film

Same function: the film has no stage dependence. On a real instrument, moving the stage by more than the probe footprint gives a new, uncorrelated speckle, and small moves shift it; that shift is how the shadow magnification is calibrated (we measured 16.5 px per 0.706 nm step on real Weizmann 4D-STEM frames, exp19). In the twin a move does nothing, so a stage-based calibration cannot be tested, and averaging over areas (a standard trick against film texture bias) gives no new information.

Suggested change: shift the film by the stage position modulo its period, and regenerate past one box.

## 3. The Ronchigram treats the gun as a point source

The profile carries `sourceSize` (0.7 A FWHM default, 1.2 A for the Schottky preset) and `dE`, and the STEM image uses the source size (`blur(img, n, S.profile.sourceSize / 2.355 / dx)`, `js/sim.js:418`). `Ronch.compute()` uses one coherent probe through one phase screen, so neither enters. Setting the source to 5 A and the energy spread to 1.2 eV leaves the Ronchigram identical to the bit.

What should happen: the Ronchigram is an incoherent sum over source positions and over defocus spread (Cc dE / E). Source size blurs the shadow image at the specimen scale: at 400 nm defocus the first Thon ring in a Ronchigram segment has a specimen period sqrt(lambda D) = 10 A, so a source of standard deviation s damps it by exp(-2 pi^2 s^2 / (10 A)^2), 0.45 at s = 2 A.

How much it matters, measured: we added both effects to our copy of the twin's simulator (incoherent mean over 8 shifted, defocus-offset probes, `ronchsim.ronch_pc`, equal to the twin at s = 0) and ran a full published-method alignment loop on 12 random films per setting (exp26):

| Source sd at the specimen | 0 | 0.5 A | 1 A | 2 A | 5 A |
|---|---|---|---|---|---|
| Aligned of 12, 5 counts/px | 12 | 10 | 1 | 0 | 0 |
| Aligned of 12, 100 counts/px | | | 12 | 3 | 0 |

Rechecked with a smoother source (64 samples frozen per film, as a real gun blurs every frame the same way; exp36): aligned 12, 10, 1 and 0 of 12 at 0, 0.5, 1 and 2 A, the same counts. Redrawing 8 samples per image had added a random shift of its own, which inflated the error after the coarse stage (438 against 254 at 2 A, exp32) but did not move the cliff.

The twin's own Schottky preset (1.2 A FWHM, sd 0.51 A) sits right at the edge of that cliff, and the default profile (0.7 A FWHM, sd 0.3 A) just inside it. A method tuned on the twin's coherent Ronchigram can therefore look solved and fail on the instrument the profile describes. Real Ronchigrams at this dose (Weizmann 17041454, Themis 200 kV) show no Thon rings in any segment (exp25), consistent with this.

Suggested change: in `Ronch.compute()`, average `|psi|^2` over a few probe positions drawn from a Gaussian of sd `sourceSize / 2.355` and a few defocus offsets of sd `Cc dE / E`. Eight samples were enough for us (correlation 1.0 against the coherent case at s = 0, 81 ms per 2048 px image on a GPU).

## 4. No shot noise in Ronchigram mode

Two acquisitions with the same settings are identical (max difference 0). Real Ronchigrams for aberration measurement are often taken at a few counts per pixel (5 counts/px in the Weizmann frames). Noise matters for method choice: at 5 counts/px our ring-fit loop drops from 99.1 to 88-96 mean score across noise realizations (exp20), and a method that looks perfect noiseless can break.

Suggested change: apply the same Poisson model as the other modes, using the set dose.

## 5. 99 A probe box: the Ronchigram repeats past ~110 nm defocus

The probe is computed on a 512 grid at dx = lambda / (2 * max(65 mrad, 1.25 * aperture)) = 0.193 A, a 99 A periodic box. A probe defocused by D has a diameter of about 2 D alpha, so at a 45 mrad aperture it wraps once D passes about 110 nm. The far field then samples a periodic film, and the Ronchigram repeats every (99 A / D) in angle: at 300 nm the predicted repeat is 86.7 px, and the image correlates 0.83 with itself shifted 86 px (0.95 in our numpy copy, exp17a).

How much it matters: large-defocus methods (Lupini-style local CTF at 300-400 nm) see a lattice, not a larger field. Our Lupini fine stage scores 99.2 in a 2048 grid (395 A box) and cannot be used in the twin at all. Sawada's method got some of its twin score from the periodic film: 80.6 in the 512 grid against 56.6 in the 2048 grid (exp13, exp18).

Suggested change: size the grid to the probe: n >= 2 * 2 D alpha / dx, or warn when the defocused probe exceeds the box.

## 6. Challenge 1 (mystery instrument) asks for Cc and dE separately, but the data fix only their product

`focalSpread()` in `js/profile.js` is the only place the TEM image uses `Cc` and `dE`: Delta = Cc * rel * sqrt((dE / 2.355 E)^2 + dVV^2 + 4 dII^2). With dVV and dII fixed, every (Cc, dE) pair on one curve gives the same focal series, and the other two acquisitions (diffraction, HAADF) don't use either. Of the 11 scored fields, these two can't both be recovered from the mystery-A files; only Delta can. Our fitter (`calib/fit.py`) fits Delta, then reports the pair with the best expected score under a uniform prior along that curve, and says so.

Suggested change: either score the focal spread, or add an acquisition that sees dE alone (an EELS zero-loss peak: `zlpParams` already takes `profile.dE`).

## Checked and not listed

A flatness metric on the Ronchigram has its minimum 13-40 A of A1 away from the true zero when coma remains (exp07). That is a limit of the metric, not of the twin.
