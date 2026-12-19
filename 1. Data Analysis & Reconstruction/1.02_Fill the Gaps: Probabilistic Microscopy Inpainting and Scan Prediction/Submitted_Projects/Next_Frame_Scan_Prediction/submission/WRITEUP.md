# Fill the Gaps: probabilistic microscopy inpainting and next-frame scan prediction

Jason Marolany. Challenge 1.2, 3rd Machine Learning for Microscopy Hackathon, December 2026. Code, models and full report: https://github.com/jasonmarolany971-afk/fill-the-gaps

## Problem
Scanning microscopes are slow, and living samples move between frames. We measure only some of the lines, reconstruct the rest, say how confident we are in each pixel, and use that confidence to choose which lines to measure in the next frame.

## Data and protocol
- **SICM**: official Zenodo record 24306933 (LBNI, EPFL, CC BY-SA 4.0). Four time-lapse scenes for training, one for validation, two for test. A separate 2022 neuron dataset (43 images) is kept out entirely.
- **STEM**: the official record contains no STEM image, so we used the graphene video of challenge 2.2 (Valleti, Ziatdinov, Kalinin, 2021). Training and test are two regions of the same sheet.
- Splits are by scene, because neighbouring frames are about 99 % alike. Masks and metrics come from the official, unmodified scripts, on missing pixels only.

## Method
1. Fill the holes with biharmonic inpainting.
2. A small U-Net (2.4 M parameters) predicts a correction and an uncertainty for each pixel. Measured pixels are never changed.
3. For the next frame, place more lines where the predicted uncertainty is high. The rule sees only its own past reconstructions, never the true frame.

Each network was trained in 28 to 40 minutes on a laptop (Apple M4).

## Results
| Test set | Best classical method | U-Net | U-Net better in |
|---|---|---|---|
| SICM, unseen scenes | 40.08 dB, SSIM 0.975 (biharmonic) | **41.06 dB, SSIM 0.981** | 95 % of cases |
| 2022 neurons, unseen dataset | 31.39 dB, SSIM 0.941 (biharmonic) | **32.01 dB, SSIM 0.946** | 84 % of cases |
| STEM graphene (not a blind test) | 23.39 dB, SSIM 0.649 (Telea) | **23.68 dB, SSIM 0.662** | 97 % of cases |

- **Mean squared error**, relative to the squared image range, drops by 22 %, 20 % and 6 % on these three sets.
- **Uncertainty.** The 90 % intervals contain the truth 92 % of the time on SICM test and 91 % on STEM. On the unseen dataset our calibration does not transfer (82 %); the raw network gives 90 % and is now the default in the code.
- **Fewer lines.** On SICM test, 10 % of regular lines already reach a mean SSIM of 0.95 on the missing pixels. The unseen dataset needs 33 %.
- **Next frame.** On two real sequences with 20 % of the lines, choosing them from the uncertainty gains 0.8 and 1.6 dB over regular lines. If the network also receives the previous frame, the total is 1.2 and 1.9 dB, of which 0.35 and 0.64 dB come from that frame itself.

## Physical plausibility
- **STEM lattice.** The network alone keeps the lattice but damps its peaks to 0.69 of their true amplitude: when unsure, an average fades. A periodic constraint without retraining adds part of the lattice back into the holes. Chosen on validation before the test, it brings the amplitude to 0.79 for 0.005 dB and is now the default; a stronger setting gives 0.89 for 0.03 dB. Retraining with a lattice loss gives 1.06 but costs 0.11 dB.
- **SICM texture.** The average is smoother than real surfaces. A stochastic version of the network, trained with an energy score, draws several plausible fills. Their spectrum error is half that of the average (0.088 against 0.181), but their distribution of values is slightly worse (0.0033 against 0.0023), and each sample is 3.2 dB less accurate than the average, as expected for a sample.

## Limits
- The first STEM model lost to Telea (22.29 dB) on a silicon cluster never seen in training. The STEM score above comes from a fix designed after seeing that failure. Both runs are reported.
- There are only two SICM test scenes and one STEM sample.
- Large holes are still hard: there, the U-Net is slightly below biharmonic on average.
- With only 10 % of the lines, guided lines do not always beat regular ones. A self-check tried on 18 December did not fix this on validation, so it was not kept.
- Line skipping was simulated from complete scans, not run on a live microscope.

## Reproducibility and disclosure
- The repository holds the code, the trained weights, the logs, the results and a demo notebook. The README gives the command for each result.
- External code and data: official starter kit, Zenodo record 24306933, challenge 2.2 video, and open-source Python libraries. No pretrained model was used.
- The first project files date from 16 December 2026, during the hackathon.
- The code, the experiments and the drafts were produced with Claude Code (Anthropic), an AI coding assistant, at the request of the author. The author recorded the video narration.
