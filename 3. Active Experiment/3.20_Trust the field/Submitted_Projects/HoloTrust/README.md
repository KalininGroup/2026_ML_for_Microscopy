# HoloTrust: should we acquire another hologram, or a better reference?

**Microscopy Hackathon 3, challenge 3.20 "Trust the field".** Team **Phase Auditors** (solo entry). Video: (https://drive.google.com/file/d/1Csim6VhSPoYMeKUcV-MCggY-wkVsBUWo/view?usp=drive_link) · Two-page summary: [HoloTrust_project_summary.pdf](HoloTrust_project_summary.pdf). Built on the [DL4EM trustworthy-holography starter](https://github.com/DL4EM/michack3-trustworthy-holography) (MIT); the starter's README is kept as [STARTER_README.md](STARTER_README.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alif1831/HoloTrust/blob/main/notebooks/02_trust_the_field.ipynb)

A smooth, statistically precise phase map can still be wrong. More frames help only when the remaining error is random. HoloTrust separates **precision** (which it estimates) from **accuracy** (which it can only partly verify), and turns both into an acquisition action:

1. **Random-noise budget from one pair.** An effective detector-noise level is read from the hologram's own Fourier spectrum, in bins that hold neither the centre band nor a sideband. No separately supplied gain is needed, provided the local spectral noise is approximately white. A parametric bootstrap pushes that noise through the **exact** starter reconstruction at fixed aperture. This gives per-pixel phase and gradient noise maps, the measurement's noise sd, and a phase-wrapping check. Fringe SNR is taken as the minimum over object and reference.
2. **Frames forecast.** From the first 2 pairs it predicts how many pairs would reach the tolerance *under the estimated noise model and stationarity*. If that exceeds the budget, it stops early. This is a forecast, not proof that the target is unreachable.
3. **Nonstationarity flags.** As pairs arrive, it checks whether their scatter matches the budget (Birge ratio). A trend or step suggests drift or specimen change, which naive averaging cannot fix (registration or re-acquisition might), so the result is flagged invalid. Zero-mean excess scatter widens the interval instead.
4. **Reference verification (added after external review).** Repeats cannot reveal a reference that is wrong in the same way every time, but an *independent* reference can. Reconstructing reference against reference cancels the object exactly. Before accepting, HoloTrust compares 4 original references with 4 fresh ones. If they disagree (|z| > 3, declared in advance), it reports `reference_inconsistent`, and the 4 extra frames are charged.
5. **Stress-test twin.** The starter's synthetic replay is extended with seven failure families, each with known truth. All policies are compared on held-out scenes using the challenge's metrics. Every object **and** reference frame is charged, and all methods use the same reconstruction, aperture and spatial resolution.

The decision code never sees truth; a test checks its identifiers.

## Results

### Held-out stress test (350 scenes, seeds ≥ 10000; method frozen on 140 validation scenes)

| Policy | Correct / 350 | Wrong / 350 | Accepted that are wrong | Frames / scene | Frames / correct |
|---|---:|---:|---:|---:|---:|
| Fixed 4 pairs | 150 | 200 | 57.1% | 8.0 | 18.7 |
| Fixed 16 pairs | 134 | 216 | 61.7% | 32.0 | 83.6 |
| Starter quality gate (official) | 54 | 13 | 19.4% | 24.8 | 161.0 |
| Gate, unadjusted looks + futility stop † | 71 | 15 | 17.4% | 12.2 | 60.2 |
| Gate, corrected looks + futility stop † | 47 | 10 | 17.5% | 11.1 | 82.4 |
| **HoloTrust** (frozen) | **67** | 14 | 17.3% | **8.1** | **42.5** |
| HoloTrust, look-corrected (ablation) | 46 | 10 | 17.9% | 6.8 | 51.7 |
| HoloTrust, no forecast stop (ablation) | 77 | 19 | 19.8% | 18.5 | 84.3 |
| Starter gate + reference check ‡ | 54 | 5 | 8.5% | 25.6 | 166.0 |
| Gate, unadjusted looks + futility + reference check †‡ | 71 | 7 | 9.0% | 13.2 | 65.0 |
| **HoloTrust + reference check** ‡ | **67** | **5** | **6.9%** | **9.1** | **47.3** |

† Stronger baselines proposed by an external reviewer and reproduced exactly. They add a projected-final-width futility stop to the starter gate and were not in the challenge starter. ‡ Added after review. The rule (k = 4, |z| > 3) was declared on validation without tuning (validation: wrong accepts 9 → 3). It is applied identically to every policy that accepts.

What these numbers support (95% scene-bootstrap CIs on paired differences):

- **Against the official starter gate:** 3.8× fewer frames per correct accept (CI 3.2–4.6) and 13 more correct accepts (CI +4 to +22). Wrong accepts are 14 vs 13 (difference +1, CI −3 to +5), so the observed wrong-accept rates are *similar*, with wide uncertainty. This does not demonstrate equivalence.
- **Against equally strengthened baselines (same look rule plus a futility stop):** the gain narrows to **1.4× fewer frames per correct accept** (unadjusted looks, CI 1.25–1.61; 4 fewer correct and 1 fewer wrong accept) and **1.6×** (look-corrected, CI 1.35–1.89; 1 fewer correct, equal wrong). So much of the official speed-up comes from adding *any* early stop. The single-pair forecast adds a further 1.4–1.6× by stopping at 2 pairs instead of 4. This is not strict dominance.
- **The reference check is the largest safety gain, and it works with any policy.** For HoloTrust, wrong accepts drop from 14 to 5 (−9, CI −15 to −4) with **no correct accept lost** and 0.9 extra frames per scene. It caught 9 of 14 accepted biased-reference scenes and raised no false flags on the 67 correctly accepted scenes. Added to the starter gate, it cuts wrong accepts from 13 to 5; added to the strengthened gate, from 15 to 7.
- **Matched comparison (every policy gets the reference check):** HoloTrust uses **1.37× fewer frames per correct accept** than the strengthened gate (CI 1.22–1.55), with 4 fewer correct accepts (CI −11 to +3) and 2 fewer wrong (CI −6 to +2). This is the fairest single number for what the single-pair budget and forecast add.
- **Independent replication on fresh seeds.** An external reviewer generated 140 new scenes (seeds 34000+, same twin, no fitting). HoloTrust's wrong accepts went from 9 to 5 with the reference check, the correct accepts stayed at 37, and the cost was 1.3 extra frames per scene. We re-ran the reviewer's probe and its CSV matched byte for byte.

### Is the reported uncertainty honest? (model-based random-noise intervals)

- **One pair predicts repeat scatter.** On synthetic data, the measurement sd predicted from a single pair matches the sd over 48 repeats (median ratio 1.03, range 0.85–1.24, 24 conditions).
- **Fixed number of pairs** (147 stationary test scenes with usable fringes): coverage is 93.9% / 95.2% / 94.6% at 4 / 8 / 16 pairs, with median half-widths 0.068 / 0.051 / 0.033 rad. The starter's t-intervals give 98.6% / 98.0% / 99.3% coverage with 0.134 / 0.071 / 0.048 rad. The two do not target the same nominal level: the starter uses look-corrected t quantiles, HoloTrust uses an unadjusted z.
- **At the look where the policy actually stopped, among accepted scenes (the number that matters):**

  | Accepted scenes | HoloTrust | HoloTrust look-corrected | Starter gate |
  |---|---:|---:|---:|
  | Scalar interval covers truth, all | 74.1% (60/81) | 78.6% | 79.1% |
  | Excluding reference-bias family | 89.6% | 93.6% | 96.4% |
  | Fixable families only | 91.5% | 94.1% | 97.6% |
  | Per-pixel 95% phase / gradient band coverage (median) | 92.7% / 93.9% | 93.9% / 94.2% | — |

  At the stopped look, the frozen HoloTrust interval under-covers (about 90–92% for a nominal 95%). Selection on scatter and on the noise estimate couples the stopping rule to the interval. The look-corrected variant is closer to nominal, at the cost of 21 fewer correct accepts. We report this rather than retune on the test set. The overlays are **pointwise detector-noise maps, not simultaneous confidence bands or total-uncertainty field maps**. The 3× RMS gradient mask is a display heuristic.

### What failed and why (good-signal scenes, all 16 pairs, n = 24 per family)

| Failure family | Excess scatter flagged | Trend/step flagged | Independent-reference check flagged | Interval covers truth |
|---|---:|---:|---:|---:|
| none (noise only) | 4% | 0% | 0% | 96% |
| fringe drift (harmless for this measurement) | 4% | 0% | 0% | 88% |
| bad frames (down-weighted automatically) | 0% | 0% | 0% | 96% |
| reference jitter (averages down; interval widened) | 96% | 8% | 12% | 96% |
| specimen drift (averaging won't help) | 96% | 96% | 0% | 8% |
| specimen change (averaging won't help) | 100% | 100% | 0% | 4% |
| **reference bias** | 4% | 0% | **88%** | **0%** |

### Real experimental data: does the noise budget transfer?

The data are the [HoloDenoiser vacuum pairs](https://zenodo.org/records/22226804): 38 pairs, a 100× exposure range, counting and linear detectors. Both holograms are vacuum. We compare the plane-detrended scatter of the measurement over a 3×3 grid of blocks with the budget predicted from the pair itself, applying the same statistic to the bootstrap.

- The median observed/predicted ratio is **0.92 (counting, n = 20, range 0.44–1.35)** and **0.90 (linear, n = 18, range 0.53–1.45)**. The effective noise gain (spectral noise power / intensity, not an independently calibrated hardware gain) is 0.88 for counting and about 23 for linear mode.
- A naive Poisson model with gain 1 fits counting mode but under-predicts the linear detector's noise by a median of 4.1×. It would accept linear-mode measurements far too early.
- No excess **plane-detrended spatial scatter** above the noise was seen in these pairs at this resolution. The plane fit can hide exactly the reference-gradient bias that matters, so this does **not** certify the absence of systematic bias. The blocks are not sequential acquisitions.

![noise budget calibration](outputs/figures/fig1_noise_budget_calibration.png)
![policy comparison](outputs/figures/fig2_policy_comparison.png)
![replay](outputs/figures/fig5_replay.png)
![confidence overlay](outputs/figures/fig4_confidence_overlay.png)
![diagnostics](outputs/figures/fig3_failure_diagnostics.png)

## Quick start

```bash
git clone https://github.com/Alif1831/HoloTrust.git
cd HoloTrust
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev,notebook]'
python -m pytest                                        # 31 tests (14 starter + 17 HoloTrust), ~10 s
python -m holo_challenge.download                       # 82 MB public vacuum holograms (verified)
jupyter lab notebooks/02_trust_the_field.ipynb          # demo: overlays, replay, results
```

| Command | What it does | Time (4 cores) |
|---|---|---|
| `python -m holotrust.assess OBJ.tif REF.tif [--radius 12]` | Assess **your own** pair: noise gains, object and reference SNR, measurement noise sd, pairs forecast, overlay with the chosen aperture. Invalid input gives `status: invalid_input` and JSON nulls. Default radius 12 matches the 512² public pairs; the 128² synthetic scenes use 8. | ~5 s |
| `python -m holotrust.evaluate --split validation` | Development replay (140 scenes) | ~1 min |
| `python -m holotrust.evaluate --split test --scenes 350` | Frozen held-out replay, all policies | ~2.5 min |
| `python -m holotrust.diagnose` | Failure diagnostics table | ~1 min |
| `python -m holotrust.experimental` | Real vacuum noise-budget check | ~2 min |
| `python -m holotrust.pipeline [--quick]` | Everything above plus figures and `outputs/headline.json` | ~10 min |

## Method details

| Component | File | Notes |
|---|---|---|
| Spectral noise floor | `noise.py::noise_variance` | Median of \|FFT\|²/N over noise-only bins in an annulus at the carrier frequency, divided by ln 2. Centre band, sidebands, second harmonics and edge-leakage axes are excluded. Noise-free or non-finite input is refused. |
| Noise budget | `noise.py::pair_budget` | Band-limited model hologram plus noise with variance gain × intensity, through the starter's `sideband_wave` and unwrap. Returns measurement sd (robust to wrapped replicas), wrap fraction, phase sd and gradient RMS maps, and object, reference and min SNR. |
| Decision | `decide.py` | Looks at 2/4/8/16 pairs. Invalid input gives `invalid_input` with null fields (never a non-finite accept). Invalid if min SNR < 2 or wrap fraction > 5%. Inverse-variance weighted mean. Interval = 1.96 × budget sd × max(1, Birge). Invalid if a trend or best-step test (scaled by residual scatter, Bonferroni over split points) has p < 0.01. Accept if half-width ≤ 0.03 rad with ≥ 4 pairs. Stop if the forecast exceeds 16 pairs. |
| Reference check | `refcheck.py` | Reference against reference (the object cancels), k = 4 fresh frames, flag if \|z\| > 3 with σ = max(budget, observed scatter)/√k. It cannot say *which* reference is right. The next action is to check a known field-free region (a vacuum region near a magnetic specimen may hold real stray fields) or take a third reference. |
| Twin | `twin.py` | Starter image model (128², carrier (0, 28), Poisson) plus seven failure families. Truth is the specimen state at frame 0. Fresh references come from their own random stream. |

**Development history (for transparency).** Two choices were changed after the first validation run: the look penalty was dropped, and the step test was scaled by within-segment scatter. The SNR, wrap and p thresholds were set in advance. The test split was first run after freezing (v1.0). After an external review (v1.1):

- the reference SNR was added to the fringe gate (0 of 350 test decisions changed);
- input guards were added;
- the stronger baselines, ablations, accepted-case coverage and the reference check were added.

No parameter of the frozen policy was changed.

## Limitations

- **A bias shared by all available references is unidentifiable.** The reference check needs a reference that does not share the bias. It missed 5 of 14 biased scenes at low counts, where 4 fresh frames are too noisy. Detector gain variation and distortion can also defeat reference correction (Hÿtch & Gatel 2021).
- The noise model assumes approximately white local spectral noise. Coloured or fixed-pattern detector noise and within-frame drift are not covered.
- The early-stop forecast is uncertain at 2 pairs. Of the 149 scenes stopped as `budget_unreachable`, fixed-16 happened to land within tolerance in 72, but it could not certify which. A stop means "unlikely to reach certified precision under this noise model", not "impossible".
- The real-data check validates noise scaling in vacuum on two detector modes. Sequential decisions and the reference check were tested only on synthetic replays: the public pairs are not repeats, and the magnetite repeat stacks (Zenodo 21108532, 3.4 GB) could not be downloaded during the hackathon.
- Failure magnitudes in the twin are our choices. Gradients are in rad/pixel; reading them as magnetic or electric fields needs separation, calibration and geometry.

## Prior art and what is new

- Noise transfer through off-axis reconstruction, with covariance from detector properties: Röder, Lubk, Wolf & Niermann, *Ultramicroscopy* 144, 32 (2014).
- Aperture-induced noise correlation and phase resolution: Wang et al., *Ultramicroscopy* 287, 114444 (2026).
- Systematic errors from detector gain variation and distortion that survive reference correction: Hÿtch & Gatel, *Microscopy* 70, 47 (2021).
- Automated series acquisition with live drift correction: Denneulin et al., *Ultramicroscopy* 271, 114119 (2025).
- Physics-informed denoising of the same vacuum data: Luo et al., *Advanced Science* (2026).
- Fundamentals and 1/(V√N) shot-noise scaling: Lichte & Lehmann, *Rep. Prog. Phys.* 71, 016102 (2008).
- The Birge ratio: Birge, *Phys. Rev.* 40, 207 (1932).

**Our claim:** HoloTrust estimates a per-acquisition random-noise budget from the spectral background and propagates it through fixed-resolution holographic reconstruction. It uses that budget to forecast acquisition needs and to diagnose inconsistent repeated phase measurements. It separates precision from unverified accuracy, and it recommends (and, when one is available, performs) an independent reference check. It is a decision-support layer, not new noise theory, a denoiser or a drift corrector.

## Data and rights

AI assistance. Code, analysis and write-up were developed with Claude (Anthropic) as an AI assistant, directed and reviewed by the team; all results are reproducible from the code in this repository.

Starter code © 2026 Bashir Kazimi and contributors, MIT. HoloTrust additions are also MIT. The vacuum holograms come from the HoloDenoiser release, Zenodo 22226804, CC BY 4.0; cite the release and its paper (see `data/README.md`). No data are committed. The downloader verifies size, MD5 and per-file SHA256.
