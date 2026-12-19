# Corrector alignment that breaks the Ronchigram wall and survives a real gun

Vadim Pascua - UW Chemistry, Raftery Lab · Batool Mutawe - UW Applied Mathematics  
Microscopy Hackathon 3, challenge 3.8, TEM-view [3] · Code: [GitHub](https://github.com/pascuavg/mic-hackathon-3) · Video, PDF: [Drive](https://drive.google.com/drive/folders/1mf6FFPsgt0ehhW94Z7cMw6j5FZZoyLL4?usp=sharing)

Automatic corrector tuning reads the aberrations from a Ronchigram, and it has two blind spots: it treats the specimen as noise, and it assumes a coherent gun. We fix both.

- **Corrector 100 on every seed, leaderboard 98.5.** Organizers' `evaluate.py` on the stock twin: 100 on public seeds 1-10 and on all 100 held-out seeds 1001-1100 (300 of 300 in our runs), with 38 of 150 images and about 20 s of CPU. TEM task 97.0. Organizer baseline: corrector 0, leaderboard 46.8.
- **The joint fit breaks the wall.** Standard Ronchigram fits, our own included, stop at 96.7 however many images they get, because the film's texture biases them. Fitting the film and the aberrations together removes that bias.
- **The scan works where the rings vanish.** Give the twin a real source size and Ronchigram tuning fails by 2 Å; reading the whole 4D scan scores 100 up to 3 Å. A Claude agent picks the method itself (31 of 31), and on real Themis data three independent estimates agree to about 1%.

![Figure 1](packaging/fig_summary.png)

*Figure 1. Mean twin score by source size; labels: seeds aligned. Point source: stock twin, held-out seeds. 0.7-3 Å: our twin fork (one physics change, the source blur, plus a scan mode; `align/twinfork/`), 5 counts/px for every method. Numbers parsed from the result files by `align/fig_headline.py`.*

## 1. Specimen bias, and the joint fit

A Ronchigram is the shadow of a thin film through a defocused probe; Sawada-style segment fits [2] read the aberrations from how that shadow distorts. The film's own texture leaks into every fit, so on random films the phase error E* stops near 2 however many images are added. We make the film an unknown too: one phase map and ten aberration coefficients, fit by gradient descent through the Ronchigram model to ten images at ±40-120 nm defocus (`align/joint_polish.py`, Figure 2c). On 36 random films, starting where our pipeline stops, median E goes **1.65 → 0.23, 36 of 36 improved**. The film is a nuisance variable: it absorbs the texture's bias without reconstructing the film (correlation 0.12 with the true one), and that is all the fit needs.

**Nothing is learned from the twin.** The twin uses one fixed film for every seed, so learning it across seeds would add points and transfer to no microscope. The fit starts from a blank film in every alignment, uses only that alignment's images, and gives the same gain on random films. Its model assumes a coherent beam, so with a finite source its margin shrinks: 40 of 40 at 1 Å, 3 of 20 at 2 Å.

![Figure 2](packaging/fig_method.png)

*Figure 2. (a, b) A finite source washes out the Ronchigram's fine structure. (c) The joint fit on one random film, from our pipeline's estimate. (d, e) One detector pixel's bright-field image: a 2 Å source blurs it but does not move it, so parallax still reads the aberration gradient.*

## 2. A real gun: the rings fade, the parallax does not

In our simulator Ronchigram tuning aligns 12 / 10 / 1 / 0 of 12 films at source size 0 / 0.5 / 1 / 2 Å: the blur takes the Thon rings to the noise floor (Figure 2b), and real Weizmann Themis 4D-STEM frames [5] show no Thon rings in 900 frames. In a 4D scan, each detector pixel's image is shifted by the aberration gradient (parallax, or tilt-corrected bright field [4]), and blur cannot move it (Figure 2d, e). In the twin fork the scan tuner scores **100 on every seed at 0.7, 1, 2 and 3 Å** (10/10, 31/31, 30/30, 10/10); also at 1 count/px (16/16), at the Ronchigram tuner's own total dose (10/10 at 2 Å), and with 5 Å drift per scan, once one extra scan at a known defocus step calibrates it (10/10).

## 3. An agent that picks its method and knows when to stop

Claude (`align/twinfork/agent.py`) gets a ring-contrast check, a coarse round and a scan round, and is not told the source size. It tunes on the rings where they hold and switches to the scan where they don't: **31 of 31 aligned** at 1 and 2 Å, 15 of 15 on held-out seeds, at about $0.10-0.30 per alignment. Without the ring reading it still aligns 16 of 16, more slowly: the reading saves time, and the scan check decides success. If the API fails, the same scripted rule takes over; alone it aligns 20 of 20.

## 4. A real microscope

On the open Weizmann Themis 4D-STEM scan, parallax gives **C1 66.0 nm, A1 0.6, B2 0.7, A2 0.6 nm, C3 0.16 µm**. The energy-filtered recording gives C1 65.2 nm. The joint fit, on ten separate 6 x 6 blocks of probe positions across both recordings, gives C1 65.5-66.7 nm and A1 0.5-0.9 nm. With no ground truth, agreement is the check. No hardware was steered, since the hackathon offers twins only; the loop runs through an instrument layer with hard limits (`align/scope.py`: step clamp, travel limit, undo, dry run).

## 5. Design choices and limits

- **All terms at once.** Shadow shift, segment magnification and parallax are each the gradient of the aberration function, so C1 through A3 come from one fit.
- **Coarse before fine, by capture range:** shadow shift [1] or a coarse scan, then segment fits or 24 x 24 parallax, then the joint fit, which polishes from within E 4 and does not rescue a far start.
- **Choose the measurement by coherence.** Rings need a coherent gun; parallax does not.
- **Measured limits.** The Ronchigram path needs about 2 counts/px (8 of 10 at 2, 0 of 10 at 1). The scan needs 16 x 16 positions (20 of 20; 12 x 12 none) and holds to 50 Å focal spread. Settings chosen on random films only.

**Next:** step the spot size on hardware; the agent should switch to the scan. **Also submitted:** 3.9 twin audit (`audit/REPORT.md`), 1.9 Thon fit (91.5 vs reference 75.2), 3.7 calibration by simulation (79.2). *\*E: phase error, units of π/4 at 30 mrad. All experiments: `align/NOTEBOOK.md`.*

**References.** [1] Akima & Yoshida, *Microscopy* 63, 325 (2014). [2] Sawada et al., *Ultramicroscopy* 108, 1467 (2008). [3] dos Reis, TEM-view, doi:10.5281/zenodo.24124292 (2026). [4] Yu et al., *Nat. Methods* 22, 2138 (2025). [5] Seifer, Houben & Elbaum, doi:10.5281/zenodo.17041454 (2025).
