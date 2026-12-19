# Blind test: reconstruction written BEFORE the secret prompts were revealed
Written 2026-12-17 ~00:45 Europe/Madrid, from the 100 choices of each run only (the 'text' field was not read).

## blind1
Reward (12 image features, z-scored within each menu; CV top-1 0.36, chance 0.05):
contrast +1.55 (chosen patch z +1.39), fine texture -0.52 (z -0.96), skewness +0.51, range z +1.02, dark area z +0.60.
No position bias. Agrees with: recon0 0.28, generic 0.16, recon1/recon2 0.00, gpt_0 0.10.
Visual check: chosen patches are split into two clearly different halves, a bright (often striped) domain next to a large dark area, with a sharp interface.
**Reconstructed prompt:** "Choose the region with the strongest contrast, where a bright domain meets a large dark domain across a sharp boundary."

## blind2
Reward (CV top-1 0.30): peak sharpness (max Laplacian) +1.01 (z +1.23), bright area -1.19, fine texture -1.02, skewness -0.71, range +0.61, detail +0.41 (z +0.76).
Agrees with: generic "most scientifically informative" 0.48, recon0 0.44, gpt_0 0.36, recon1/recon2 0.00.
Visual check: chosen patches show thin dark lines (domain walls), often curved, looped or meeting at junctions, on a mid-grey background, not on bright or finely striped areas.
**Reconstructed prompt:** "Choose the region containing a thin, dark, curved domain wall (a boundary line), preferably bending, closing into a loop or meeting another wall."
