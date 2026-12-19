# Cascade Hunter: two-minute video pitch

Six slides ([PDF](Cascade_Hunter_Project_Presentation.pdf)), about 2 minutes at a clear, measured pace.
The same text is in the speaker notes of the [PPTX](Cascade_Hunter_Project_Presentation.pptx).

## 1. Cascade Hunter (0:00-0:15)

At about 1.1 degrees, two graphene sheets produce a striking sequence of spectral jumps called a cascade.
Physicists can simulate cascades, but nobody knows which simulation matches which real sample.
Cascade Hunter answers that from the microscope map alone.

## 2. Which theory made this map? (0:15-0:35)

Each map hides three numbers: twist angle, screening and tunnelling ratio. Between theory and measurement the
microscope distorts everything: gate calibration, broadening, tip gating and noise. So we treat every map as the
output of a known simulator, not as a label for a black-box classifier.

## 3. Reproduce, then rank (0:35-1:00)

Cascade Hunter proposes candidates with a gate-map table search over all 86 theory nodes. For each one it
re-renders the noise-free current and fits the instrument, including a scale for every gate column. Calibrated
probabilities then pick the answer with the best expected near-hit score. Blocking checks run first: our operator
matches the official generator to 3 × 10⁻¹⁴.

## 4. 0.975 on the official development maps (1:00-1:20)

On the 60 official development maps we score 0.975 weighted near-hit, against 0.833 for the baseline. Easy and
medium are perfect; hard is 95 % near and 90 % exact. The truth has the lowest misfit on 59 of 60 maps. All 240
hidden maps are predicted with uncertainties.

## 5. Same engine, real STM maps (1:20-1:38)

The same engine fits real STM maps blind. On the Wong 2020 device it finds θ = 1.08° against 1.06° measured, with
ε = 4 and tunnelling ratio 0.7 at both resolutions, and again on the same device at 0.2 K.

## 6. We measured the theory's bias, and our own (1:38-2:00)

At the assumed parameters of the QMC reference, the fast IPT solver narrows the pinned windows by 40 %. On QMC-made
maps we get the tunnelling ratio right every time, but ε comes out three units too high, and the misfit flags it. Everything is
reproducible from the public repository. Thank you.
