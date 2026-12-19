# Grading AFM image quality on silicon from the two scan passes
Challenge 1.12, Data quality (Nanosurf). Harshit Sethi, team MicroCheck.
## I. Introduction
Silicon imaged by atomic force microscopy (AFM) is rough at about 0.2 nm, so noise can look like signal. Nanosurf asks for a quality score that serves as a reward for tuning and as a criterion for tip wear. Usually the power spectrum is cut at a size below which data count as noise or tip-limited [1, 2]. Cryo-electron and light microscopy read resolution from two independent half-data sets [3, 4], an approach found unreliable on AFM topographs [5]. Trace/retrace agreement has served as a tuning reward [6, 7], and other work trains classifiers of AFM scan quality [8], scores images from wavelets without a reference [9], or clusters tip states on atomic lattices [10].

Every AFM line is recorded twice, forward and backward. The surface repeats in both passes; random noise does not. We used the two passes inside each scan to separate surface from noise at each feature size, giving a score Q and two diagnostics, Blur for the feedback and Sharpness for the tip, with no training. We tested it first on Nanosurf's 40 silicon scans, then in an ablation study on simulation and other labs' data.

## II. Data and method
Nanosurf provided 40 real AFM scans of silicon, measured in WaveMode on a Nanosurf AFM between 7 and 14 November 2025 with WM0.3PTD probes (nominal tip radius 10 nm). Each scan is 1 µm × 1 µm, 500 × 500 pixels at 2 lines/s, and every file stores both the forward and backward pass. The file names give four probes, Albert (8 scans), Bob (16), Clara (8) and Diana (8); each name has its own probe calibration, so we treat each name as one tip. The scans carry no labels, and every file has timestamps.

Our score rests on the fact that an AFM records every line twice, once in the forward and once in the backward pass. The surface repeats in both passes, while random noise does not. Feedback lag smears the image only along the scan line and shifts the two passes in opposite directions, whereas a blunt tip blurs in both directions. We combine three measurements, with no training, into Q = √(Match × Detail) × Clean, which runs from 0 (do not use) to 1. The table gives the definitions.

| Metric | What it measures | Definition |
|---|---|---|
| Match | Correlation of the two passes a, b | Σab/√(Σa²Σb²) |
| Detail | Pass agreement per feature size, 5 to 100 nm | ⟨A·B*⟩/√(⟨\|A\|²⟩⟨\|B\|²⟩), line-wise Fourier transforms, averaged |
| Clean | Absence of artifacts | (1 − stripes)(1 − damaged lines)(1 − copied lines)(1 − ringing) |
| Blur (nm) | Feedback lag; rising Blur → retune feedback | Phase delay between passes = 2·arctan(Blur / feature size) |
| Sharpness (dB) | Tip state; falls in both directions → replace tip | 10·log10(fine/coarse shared detail), along and across lines, Blur removed |

Clean marks a line as damaged when it jumps more than 1.7 times as far from its neighbour as the calmest lines, and finds stripes as a spectral spike 2.5 times above the smooth spectrum. Clean is set to 0 when the raw line-to-line noise is missing, as in filtered data. We set these limits by hand. Scoring takes under 0.1 s per scan.

## III. Results on Nanosurf's scans

On untouched scans, 92 to 96% of the image power is surface for features larger than 20 nm, while below about 6 nm it is mostly noise (Fig. 1a, b). In height, surface is 0.17 to 0.21 nm rms and noise 0.04 to 0.06 nm rms. Surface and noise are equal at about 5.5 nm for Bob and Diana and about 7 nm for Albert and Clara. This size marks where surface detail ends and noise begins in these scans.

![Surface and noise in Nanosurf's scans](figures/1_nanosurf_scores.png)

*Fig. 1. Nanosurf's 40 untouched scans. (a) Forward pass, backward pass and their difference for one scan (Diana), 280 nm wide, same grey scale; the delay between passes was removed first. The surface cancels and noise of 0.05 nm rms per pass remains. (b) Share of image power that is surface (present in both passes) versus feature size; dashed line, half surface and half noise. (c) Detail of one scan versus its agreement with a later scan of the same spot, 33 pairs; dashed line, identity.*

Q is steady over time within each probe: 0.81-0.86 for Albert, 0.88-0.90 for Bob, 0.81-0.85 for Clara and 0.90-0.91 for Diana, and no scan raised a warning. Blur is 28 nm for Albert, 22-24 nm for Bob, 11-12 nm for Clara and 8-9 nm for Diana. Sharpness does not fall steadily for any probe, so no tip wore out during the dataset. One scan with Match 0.93, Detail 0.89 and Clean 1.00 gives Q = √(0.93 × 0.89) × 1.00 = 0.91.

For 33 pairs of scans of the same spot (Fig. 1c), Detail from the earlier scan's two passes predicted its agreement with the later scan (mean 0.85 predicted, 0.83 seen, correlation 0.93 across pairs). A later scan has new noise but the same surface, so this checks Detail without simulation.

We then added faults invisible by eye (Fig. 2), counting one as noticed when Q falls by more than twice its scan-to-scan scatter for that probe. Extra noise of about 0.03 nm rms was noticed in 40 of 40 scans, stripes of about 0.03 nm in 24 of 40. At 0.01-0.02 nm, extra noise was noticed in about half (21 and 24 of 40), stripes in 0 of 40. Smoothing with a 0.5-pixel Gaussian sets Q near 0 in 40 of 40. Line-offset noise is removed by line levelling, so Q cannot see it. Clear faults were noticed by at least one metric in 275 of 280 damaged scans. Because no tip wore out in the data, we blunted the tip by computer in 400 series of Nanosurf scans; the tip alarm went off in all 400, with 7 false alarms in 400 series without wear.

![Faint faults](figures/18_faint_examples.png)

*Fig. 2. Faint faults on one Nanosurf crop (140 × 140 pixels, 280 nm): untouched (Q 0.85), +0.03 nm noise (Q 0.82), +0.03 nm stripes (Q 0.84) and +0.06 nm stripes (Q 0.76).*

## IV. Ablation study

Nanosurf's scans carry no labels, so the true quality is known only in simulation. We simulated 300 AFM scans of known surfaces, with true quality 1 − mean squared error / surface variance, and "rank" is the rank correlation of a score with true quality over these scans. Q ranks at 0.95 and let through none of 94 bad images (plain correlation let through 54).

### IV.1 Which parts of Q are needed?

We removed one part of Q at a time (first table below). Without Clean the rank falls to 0.42 and 112 edits go undetected, without Detail no blunt tip is seen, and without Match the rank drops to 0.92. Each part therefore guards against a different problem.

| Version | Rank (simulation) | Edits not detected (of 160) | Blunt tips seen (of 40) |
|---|---|---|---|
| Full Q | 0.95 | 8 | 30 |
| without Match | 0.92 | 6 | 36 |
| without Detail | 0.94 | 8 | 0 |
| without Clean | 0.42 | 112 | 30 |

### IV.2 Other scores and machine learning

Two models trained on 2650 simulated scans (average of 3 trainings) and a one-pass model rank simulated scans slightly better than Q (second table), but they see few blunt tips and fail on another laboratory's scans. Fourier ring correlation sees every blunt tip but ranks at 0.07. Moving all limits by ±20% at random leaves the rank at 0.95.

| Score | Rank (simulation) | Blunt tips seen (of 40) | Missed on another lab (of 186) |
|---|---|---|---|
| Q | 0.95 | 30 | 9 |
| Random forest | 0.97 | 1 | 102 |
| Neural net | 0.98 | 16 | 67 (44 to 94) |
| One-pass model | 0.97 | 0 | – |
| Plain correlation | 0.26 | – | 110 |
| Pass difference [6] | 0.27 | 8 | 108 |
| Fourier ring correlation | 0.07 | 40 | 110 |
| SSIM [11] / PSNR | 0.33 / 0.05 | – | 111 / 118 |

### IV.3 Tuning reward and other laboratories

We scanned 12 simulated surfaces at 15 feedback gains each. The gain picked by Q gives a true quality of 0.81, against 0.73 for a random gain and 0.83 at best; plain correlation also picks 0.81, as no artifacts are present. We did not try this on a live AFM.

On 31 RNA-on-mica scans from another laboratory [13], each damaged in 6 ways, Q missed 9 of 186 damaged scans (all with added noise) and the other scores 108 to 118. A scan ruined from the start ranks last of 31 by Q (0.04) and 17th by SSIM (Fig. 3). On gold imaged under loud sound [14], Clean is below 0.3 on 6 of 7 images and 1.00 on 2 calm images. With really worn tips on a spiky sample [14], Sharpness rose instead of falling, so the tip check fails there; it suits flat rough surfaces.

![Other laboratories](figures/15_other_labs.png)

*Fig. 3. RNA-on-mica scans from another laboratory [13]: two good scans and one ruined scan with their Q and SSIM, and the number of the 186 damaged scans each score did not detect.*

## V. Conclusions and limitations
On Nanosurf's 40 scans, the two passes separate surface from noise per feature size: 92 to 96% of the power above 20 nm is surface, and noise dominates below about 6 nm (Fig. 1b). Q stayed steady within each probe, Sharpness showed no wear, and Detail predicted agreement with a repeat scan of the same spot (correlation 0.93 over 33 pairs, Fig. 1c). Extra noise of 0.03 nm rms, invisible by eye, lowered Q in 40 of 40 scans. Q therefore serves as the requested score. Its use as a tuning reward was shown only in simulation (true quality 0.81 against 0.73 for a random gain), and the tip criterion only on computer-blunted tips (alarm in 400 of 400 series).

Several problems remain open. We did not test a really worn tip on silicon, and on a spiky sample [14] worn tips raised Sharpness instead of lowering it, so the tip check failed. Tall objects set off the damaged-lines warning in 27 of 31 RNA scans [13], gratings look like stripes, a tip bad from the start looks normal, and line levelling hides line-offset noise from Q. The next step is to wear a real tip on silicon on a Nanosurf AFM and check each verdict against the actual tip.

**Data and code.** Nanosurf's 40 scans; other labs' open data [13, 14]. Code and README: [github.com/sethih10/ml-microscopy-hackathon](https://github.com/sethih10/ml-microscopy-hackathon).

## References
\[1\] [Jacobs, Junge, Pastewka, power spectral density analysis of surface topography, 2017.](https://doi.org/10.1088/2051-672X/aa51f8) \[2\] [Sanner et al., scale-dependent roughness parameters, arXiv:2106.16103, 2022.](https://arxiv.org/abs/2106.16103) \[3\] [Rosenthal and Henderson, Fourier shell correlation resolution in cryo-EM, 2003.](https://doi.org/10.1016/j.jmb.2003.07.013) \[4\] [Banterle et al., Fourier ring correlation in light microscopy, 2013.](https://doi.org/10.1016/j.jsb.2013.05.004) \[5\] [Fechner et al., Fourier ring correlation on AFM topographs, 2009.](https://doi.org/10.1016/j.bpj.2009.02.011) \[6\] [Liu et al., trace/retrace agreement as AFM tuning reward, arXiv:2408.04055, 2024.](https://arxiv.org/abs/2408.04055) \[7\] [Mandal et al., trace/retrace agreement as AFM tuning reward, arXiv:2501.10385, 2024.](https://arxiv.org/abs/2501.10385) \[8\] [Zhang et al., trained network sorting AFM scans, arXiv:2602.04051, 2026.](https://arxiv.org/abs/2602.04051) \[9\] [Pruchnik et al., reference-free AFM image quality from wavelets, 2024.](https://doi.org/10.1038/s41598-024-53846-y) \[10\] [Irandoost et al., tip-state clustering on atomic lattices, NC-AFM 2025 abstract, 2025.](https://www.nims.go.jp/group/Nanoprobe/NC-AFM2025/Abstract/P77_Farzin%20Irandoost.pdf) \[11\] [Wang et al., structural similarity index (SSIM), IEEE Trans. Image Process., 2004.](https://doi.org/10.1109/TIP.2003.819861) \[12\] [Gujrati et al., power spectrum slope as image quality measure.](https://par.nsf.gov/biblio/10065486) \[13\] [Verstraeten and Göpfrich, RNA-on-mica AFM scans (JPK), Zenodo, 2025.](https://doi.org/10.5281/zenodo.17180007) \[14\] Zieliński, AFM data sets: [worn tips](https://doi.org/10.34808/eyjz-2153), [sound on gold](https://doi.org/10.34808/ybw9-ka26), [calm scans](https://doi.org/10.34808/d72n-hv87), 2021.
