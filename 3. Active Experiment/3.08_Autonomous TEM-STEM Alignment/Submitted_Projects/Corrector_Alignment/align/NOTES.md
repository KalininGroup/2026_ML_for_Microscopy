# 3.8 corrector: what the episode gives us

- Baseline reproduced Dec 14 at TEM-view `54f8bba` (kit patches applied on connect): TEM 93.6, corrector 0, leaderboard 46.8.
- Sealed episode: mode `ronch`, Au nanoparticles on carbon specimen, 200 kV, aperture 45 mrad, knobs at 0. `acquire()` takes 0.41 s and returns a 256 x 256 float image, empty calibration. A repeat acquisition is identical (no noise).
- `analyze()` has nothing for Ronchigram mode and a failed call still costs one unit of budget.
- Hidden ranges (js/scenarios.js): C1 ±2–40 nm, C3 ±6–60 µm, A1 8–118 nm, B2 120–2520 nm, A2 120–2520 nm, A3 0–15 µm. True optics = knob + hidden, n-fold terms added as vectors at n·angle.
- `align/ronchsim.py` reproduces the twin's Ronchigram exactly (correlation 1.0, seeds 1 and 2), 0.4 s per image in numpy.

## Twin limits (not exploits, but don't build on them)

- **The probe box is 99 Å.** The twin computes the probe on a 512 grid at 0.193 Å, so a defocused probe wider than 99 Å wraps around the periodic box. That happens past about D = 110 nm at 45 mrad (probe diameter 2·D·θ). Beyond it the Ronchigram repeats every 99 Å / D in angle: at 300 nm the image correlates 0.95 with itself shifted 87 px, exactly the predicted repeat (`align/exp17a_wrap_check.py`). Measurements at large defocus in the twin see this lattice, not a bigger field of view. Audit finding. The Sawada defoci (40–130 nm) touch the edge only at 120 and 130 nm.

## Banned: exploits we never use

The README disqualifies any entry that reads hidden values or exploits a leak. Reporting a leak earns credit in challenge 4 (3.9 on the board).

1. **The fixed film.** Every episode uses the same amorphous film (seed 99 in `Ronch.film`). No fitting against it, no stored copy of it, no template from a twin Ronchigram. Training and testing use random films from `ronchsim.film(dx, rng=...)`. Audit finding.
2. **The stage does nothing to the film.** Moving the stage shows the same speckle. Don't rely on that in either direction. Audit finding.
3. **Hidden state.** Inside `align()` only `set`, `command`, `aberrations`, `acquire`, `analyze`, `state`, `step`. Never touch `tem._m`, private attributes, the transport, the Node process, files the simulator writes, environment variables or the kit's internals.
4. **The answer by another route.** No `score`, `reveal`, `challenge`, `end_challenge` inside `align()` (blocked anyway), and none of their output saved for the submission to read. `reveal()` is only for checking our own code offline.
5. **Seeds.** No answers, constants or branches keyed to a seed. Development seeds 1-10 are for scoring only; tuning happens on our own random draws from the published ranges. Leaderboard seeds are secret.
6. **The scorer's own numbers.** `flat_mrad`, the explain text and the phase budget come from the true optics. Only our own measurements go into decisions.
7. **Self-contained.** numpy, scipy, scikit-image, torch, jax only. No network, no LLM in the scored run.

Fine to use: switching modes and measuring like an operator would (for example a CTF fit in TEM mode), the published hidden-value ranges as priors, and the simulator's physics (equations, units, detector geometry) for training data.

If something new looks like a leak: stop, write it down here, don't use it, and put it in the audit report.
