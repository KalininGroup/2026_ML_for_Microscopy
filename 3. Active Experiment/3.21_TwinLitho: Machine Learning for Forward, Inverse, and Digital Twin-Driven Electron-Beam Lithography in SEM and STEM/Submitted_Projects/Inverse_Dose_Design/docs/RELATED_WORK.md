# Related work, and what the literature check changed

We checked each physics and method claim in this repository against published
work, searching the Valency research corpus (arXiv + PubMed) through its MCP
connector. Each entry below gives the claim, what the literature says, and
whether we changed anything. Statements are based on the papers' abstracts;
we did not read full texts.

## Methods: our ideas have clear precedents in optical inverse lithography

| Our component | Closest published work | Verdict |
|---|---|---|
| Threshold-aware (margin) loss instead of squared error on exposure | Cost functions built on the *resist image* rather than the aerial image are standard in optical inverse lithography: Yu & Yu, [Opt. Express 18, 23331 (2010)](https://doi.org/10.1364/OE.18.023331) compare cost functions and find a resist-image-dominant cost works best; mask design posed as a pixel-based inverse imaging problem: Poonawala & Milanfar, [2007](https://pubmed.ncbi.nlm.nih.gov/17357736/); gradient-based inverse lithography: Ma & Arce, [2007](https://pubmed.ncbi.nlm.nih.gov/19550790/) | Not new as an idea. What we add is the observation that the TwinLitho baseline fits 1.4 × target with squared error, and that switching to a threshold-aware loss is what lifts held-out IoU from 0.32 to 0.93. README now says so. |
| Physics-loss CNN trained with no dose labels | Label-free neural ILT trained through the lithography model: Chen et al., [Opt. Express 30 (2022)](https://doi.org/10.1364/OE.472495); model-driven CNN without labelled data: Chen et al., [Opt. Express (2025)](https://doi.org/10.1364/OE.557102); physics layer inside the network: Ma & Hao, [Appl. Opt. (2023)](https://doi.org/10.1364/AO.503332) | Same principle, shown for optical masks. Ours is the e-beam dose version on this benchmark. |
| Robust planner over a grid of processes | Expectation over process variables (defocus, aberration) in level-set ILT: Shen et al., [Opt. Express 19, 5511 (2011)](https://doi.org/10.1364/OE.19.005511); statistical variations in source-mask optimisation: Jia & Lam, [Opt. Express 19, 19384 (2011)](https://doi.org/10.1364/OE.19.019384) | Same family. Ours uses a soft worst case over dose and blur, with a sealed validation/test protocol. |
| Fast-write planner (fewer shots at the same IoU) | Sparsity-promoting inverse lithography to cut variable-shaped-beam shot count: Wu et al., [Opt. Express 23, 26919 (2015)](https://doi.org/10.1364/OE.23.026919) | Direct precedent. Ours is the per-pixel analogue for the digital twin's settle-per-shot time model. |
| Closed loop: calibration prints, fit, then plan | Open-loop EBL is "blind"; in situ feedback from a self-developing resist used to tune the beam: Dey & Cui, [Nanoscale Res. Lett. 9, 184 (2014)](https://doi.org/10.1186/1556-276X-9-184); dose varies shot to shot through charging, source instability, column drift and shot noise, motivating real-time dose control: Yang-Keathley et al., [Nanotechnology (2021)](https://doi.org/10.1088/1361-6528/abcaca) | Supports our main lesson that measuring the process beats planning harder. |

## Physics claims

**The benchmark's double-Gaussian PSF.** Hougs et al., [Nanotechnology (2026)](https://doi.org/10.1088/1361-6528/aec1e7) ([arXiv:2506.21236](https://arxiv.org/abs/2506.21236)) measured process PSFs at 150 kV and found the double-Gaussian model off by up to four orders of magnitude; a power law plus a Gaussian fits measurements and Monte Carlo. Mao et al., [2025](https://doi.org/10.1186/s11671-025-04264-0) report the same kind of composite model working better for proximity correction. **Changed:** our stress test only had an exponential tail, so we added a power-law tail (`scripts/powerlaw_tail.py`, generic parameters, not fitted to either paper). On 16 unseen layouts, moving 0 / 4 / 8 / 15 % of the energy into the tail gives:

| Tail share | Host v2 inverse | Ours, nominal | Ours, robust | Ours, fast write |
|---|---|---|---|---|
| 0 % | 0.44 | 0.95 | 0.95 | 0.96 |
| 4 % | 0.45 | 0.95 | 0.95 | 0.96 |
| 8 % | 0.48 | 0.94 | 0.94 | 0.95 |
| 15 % | 0.52 | 0.92 | **0.94** | 0.92 |

The plans degrade slowly, and the robust planner holds best at the largest tail. (The host's plan under-doses, so extra energy from the tail slightly helps it.)

**Where the nanometre-scale blur comes from.** Manfrinato et al. measured the STEM-EBL PSF at 200 keV and reached 2 nm isolated features in HSQ, [Nano Lett. (2013)](https://doi.org/10.1021/nl304715p), and showed that spot size, secondary electrons and volume plasmons set the PSF at sub-10 nm, [Nano Lett. (2014)](https://doi.org/10.1021/nl5013773). Our Monte Carlo now includes substrate secondary electrons (Lin & Joy, Surf. Interface Anal. 37, 895 (2005), doi:10.1002/sia.2107): they add only 0.1-2 % to the resist exposure at 30 keV, so they do not explain a 13 nm halo either; SE made inside the resist are still not modelled. This is consistent with our Monte Carlo finding that substrate backscatter at 30 keV spreads over micrometres, so the benchmark's 13 nm, 18 % halo must stand for something else (resist and secondary-electron processes, or a modelling choice). **Unchanged.**

**Backscatter yield of Si.** Our Monte Carlo (`third_party/bse_sim`) gives η = 0.167 at 30 keV against 0.164 from Reuter's empirical formula, and a maximum depth of 9.0 µm against the Kanaya-Okayama range of 9.3 µm (validation log of the buried-bse project). A recent empirical fit of η and the backscattered-energy coefficient over 1-30 keV: Rau & Zaitsev, [Ultramicroscopy (2025)](https://doi.org/10.1016/j.ultramic.2025.114196). **Unchanged.**

**Shot noise.** Kruit & Steenbrink, [2006](https://pubmed.ncbi.nlm.nih.gov/16502622/): line-width variation from electron counting statistics is inversely proportional to dose, so throughput cannot be bought with ever more sensitive resists. Our fast-write planner keeps total dose within 5 % of the nominal plan, so it does not trade shot noise for speed. **Unchanged.**

**Scan order and charging.** Mun et al., [2004](https://pubmed.ncbi.nlm.nih.gov/19780323/): charge-induced pattern distortion depends on the time interval and proximity between exposures, and randomising the write order reduces it. **Changed:** our shape-by-shape short path writes neighbouring pixels back to back, which this work suggests can worsen charging on insulating substrates. The README now says so, and the short path stays an analysis, not a recommendation.

**The digital twin's dwell and settle defaults.** We searched the host's publications (K. Elibol, including EBL work with R. G. Hobbs, [Nanotechnology (2022)](https://doi.org/10.1088/1361-6528/ac8812)) for a published basis for the 0.01 µs tick and 0.1 µs settle. No abstract states one. We therefore keep the host's values unchanged everywhere.
