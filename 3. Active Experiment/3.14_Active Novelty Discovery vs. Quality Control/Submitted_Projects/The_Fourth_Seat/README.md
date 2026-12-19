# The Fourth Seat

**Selective verification of microscopy outliers** · [MicHack3 challenge 3.14](https://miro.com/app/board/uXjVH5mMH78=/?moveToWidget=3458764690184648060) · Yan Jiaxing · Hainan Normal University · Solo student entry

[Download the 2 min 03 s pitch](https://github.com/lilinmadoka/michack3-fourth-seat/raw/refs/heads/main/FourthSeat.mp4) · [One-page PDF](FourthSeat.pdf) · [Transcript](Transcript.md) · [Example decisions](results/example.csv)

An unusual spectrum may be a local response or a measurement artifact. If we can only revisit a quarter of the alerts, which ones should we check? And what if a real change disappears when we look again?

The first experiment learns **where extra evidence is most likely to correct a decision** using controlled injections on measured backgrounds. A separate experiment tests **which sites to keep for human review** in measured records without mechanism labels. These are two independent tests. Their gains cannot be added.

## Run in a few minutes

Use Python 3.12. The commands below run from the repository root in a POSIX shell. The recorded environment was macOS on Apple Silicon, Python 3.12.15. The audit only needs NumPy. The complete runs use the pinned packages.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
```

The offline check covers 450 spatial summaries, 382 review lists, disjoint coordinates, actual budgets and access order. It also masks unpaid measurements and checks that the forward decisions stay unchanged. Use the steps below to regenerate the results from their public sources. Each loader verifies a SHA-256 digest. No microscope, API key, pretrained weights or GPU is required.

### 1. Classify alerts and choose probes

```sh
python -m pip download --no-deps --only-binary=:all: mexpsimu==0.1.1
cp mexpsimu-0.1.1-py3-none-any.whl mex.whl
python triage.py
python spatial.py
```

[triage.py](triage.py) runs one held-out batch and writes **example.csv**. The callback receives a candidate index and a local pixel offset. It sees no simulated label. For example, alert 24 starts at a novelty score of 0.572. After probes at (1, 0), (0, 1) and (4, 0), the score falls to 0.061. The injected artifact was initially a false alarm. Scores are classifier votes, with a threshold of 0.5. They are uncalibrated for physical discovery.

To use the policy on another replay, supply 64 centered, scaled spectra and 128 references in the same units, shaped as site × cycle × voltage. Use the reference median at each cycle and voltage, divided after subtraction by the square root of the median squared RMS of reference residuals. Use a consistent local coordinate frame and a matched waveform axis.

```python
from pathlib import Path
import spatial
from triage import triage

fields = list(spatial.load(Path("mex.whl")))
trained = spatial.fit(fields, hold=0)
obs, bank, truth = spatial.episode(fields[0], 316100, "mixed")
offset = {(1, 0): 1, (0, 1): 2, (4, 0): 3, (0, 4): 4}

def query(i, dx, dy):
    return obs[i, offset[dx, dy]]

records = triage(obs[:, 0], bank, trained, query, budget=16)
print(records[24])
```

The demo checks all 48 query calls against the vectorized replay. A missing, malformed or nonfinite follow-up leads to a pending decision with no score. No replacement probe is granted. A separate all-missing test checks that all 16 selected cases go to manual review. This is a research callback. Hardware timing, calibration, motion and acquisition control would require instrument-specific validation.

[spatial.py](spatial.py) writes **trials.csv** and **summary.csv**. The latter corresponds to [results/spatial.csv](results/spatial.csv). Floating point and tree ties can differ slightly by system. Each test field contributes 64 batches of 32 simulated positives and 32 artifacts per scenario. The 128 reference sites are disjoint from query sites. For each other field, 40 batches train the center and follow-up Extra Trees classifiers and 24 additional batches train the regressor. Sites can recur across batches. The target is correctness after verification minus correctness before verification. An overturned correct decision costs one point. Only the initial features and score enter allocation. Two adjacent probes determine the direction of the third. The vectorized benchmark computes potential outcomes offline and uses only purchased outcomes for decisions.

**Balanced accuracy at 240 spectra** = 128 references + 64 centers + 16 × 3 probes. Equal weight per held-out field. Classes share a waveform generator. Injected spatial footprints and cycle persistence distinguish local signals from streaks, isolated distortions and single-cycle disturbances.

| Test | Random | Deviation | Uncertainty | Expected gain | Gain, fixed axis |
|---|---:|---:|---:|---:|---:|
| Mixed, primary | 72.97% | 73.40% | 74.19% | **75.70%** | 75.00% |
| Donor waveform differences | 70.05% | 71.09% | 69.86% | **73.76%** | 72.92% |
| Tilted interference | 67.86% | 68.26% | 67.72% | 69.56% | **70.35%** |
| Short-lived positives | 55.89% | 56.89% | 56.97% | **61.18%** | 60.29% |
| Same observations, opposite labels | 50% | 50% | 50% | 50% | 50% |

At the primary budget the false positive rate falls from 47.04% to 42.89% versus uncertainty, while recall falls from 95.41% to 94.29%. Fixed direction wins on tilted interference. A deliberate label inversion gives a 50% paired control by construction. Repeated simulations do not create independent samples or establish the origin of measured outliers.

### 2. Test the fourth review seat on archived cycles

```sh
curl -fL --retry 3 'https://raw.githubusercontent.com/arpanbiswas52/varTBO/65ec264264c3b3df6b792d832cc8a2d866efbe55/loop_mat.npy' -o loop_mat.npy
python temporal.py --boars-only
curl -fL --retry 3 'https://zenodo.org/records/7468009/files/SSRPFM_Off_Field.h5?download=1' -o SSRPFM_Off_Field.h5
python temporal.py
```

[temporal.py](temporal.py) produces **temporal.csv**. Compare [the submitted lists and charged positions](results/temporal.csv). The first-cycle-only comparator uses zero extensions. Its ranking is derived from the first readings alone. For the other arms we extend exactly 24 of 32 records and retain four sites. BOARS batch mode selects after all first cycles, so it cannot make a same-pass decision. Forward mode visits sites in a planned serpentine order. At each site it either extends immediately or moves on. The causal threshold is the past residual quantile at one minus the remaining budget fraction. A fixed random schedule is also included. The callback cannot read cycle three. Missing inputs stop the replay for review.

1. Mean-center each waveform, then subtract the coordinate-wise median of the 32 centered first cycles. Let a and b be residual RMS values on cycles one and two and c their cosine. Rank extended sites by min(a,b) × max(0,c).
2. Keep the first three. Protect the fourth if a is above its batch upper quartile, b/a ≥ 0.75 and c ≥ 0.70. Otherwise a strong outsider with b/a ≤ 0.65 or c ≤ 0.25 may replace it. Choose the largest initial strength weighted by the larger of fractional decay and lost positive cosine.
3. Lock the lists. Only then use the held-out third cycle. Both proxies require a strong first cycle. Persistent requires upper-quartile late strength and cosine ≥ 0.70. Brief requires late strength at or below its median or cosine ≤ 0.25. These are within-record patterns. A shape change can qualify without an amplitude drop.

| Review policy | BOARS batch, 36 blocks | BOARS forward, 9 blocks | PMN forward, 25 blocks |
|---|---:|---:|---:|
| First cycle only | 64 / 11 | 23 / 0 | 0 / 98 |
| Ordinary | 79 / 3 | 25 / 0 | 0 / 11 |
| Guarded | **79 / 13** | **25 / 1** | 0 / 31 |
| Unconditional swap when eligible | 76 / 18 | 23 / 1 | 0 / 31 |
| Fixed random schedule, guarded | n/a | 23 / 1 | 0 / 32 |

Cells count **persistent / brief** hits. Forward results use causal allocation unless marked fixed. The guard changed 14 retrospective lists. No block lost a persistent hit. In block 2, site 146 replaced 568 because its waveform changed direction, and the held-out cosine was 0.23. On PMN-0.4PT, only one of 800 sites met the persistent proxy and every policy missed it. The inexpensive first-cycle baseline dominates for brief hits there. Validate locally before enabling extensions.

[cohorts.json](cohorts.json) freezes zero-based grid IDs and visit order. In the 60 × 60 BOARS field, each 10 × 10 block excludes 56 sites used for an earlier exploratory comparison. The batch test draws 32 of the remaining 44. Four adjacent blocks then supply 48 unused sites for each forward test, of which 32 are drawn. The separate 50 × 50 PMN field uses 32 per 10 × 10 tile. Its fitted PR columns 902 through 1351 give three aligned 150-step cycles after excluding the extra final chirp and reversing odd acquisition rows. Neither field supplies independent repeat triggers, hardware clocks or mechanism labels.

**Scope.** No claim of a 20% increase in verified discoveries or reduction in instrument time. A real test would compare deduplicated, blindly adjudicated discoveries on independent specimens at equal total time and reviewer capacity, with registered revisits, matched acquisition conditions and explicit missing-evidence handling.

## Sources and disclosure

- Yongtao Liu, [challenge quickstart](https://github.com/yongtaoliu/notebooks/blob/main/mexpsimu_quickstart.ipynb) and [MExpSimu 0.1.1](https://pypi.org/project/mexpsimu/0.1.1/). The three PTO BEPS arrays supply the measured backgrounds. The loader reads only those arrays from the wheel.
- Biswas et al., [npj Computational Materials (2023)](https://doi.org/10.1038/s41524-023-01191-5), [varTBO research archive](https://github.com/arpanbiswas52/varTBO/tree/65ec264264c3b3df6b792d832cc8a2d866efbe55). Scientific research use. The tutorial grid is considered one field.
- Ligonde et al., [study](https://doi.org/10.1002/apxr.202200090), [Zenodo 7468009](https://doi.org/10.5281/zenodo.7468009), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [author notebook](https://github.com/SmartLabGaTech/Data-Curation-for-PFM-Contributors/tree/af16bbfa39600ac80e23b8afdc49dffa33a98ba5). Reordered and subset as described above. Original datasets stay with their publishers.
- **Before the hackathon** I explored EELS anomaly ranking, BEPS background whitening, repeatability, directional probing and quality checks including [ActiveQC](https://github.com/hasanjawad001/curiosity-driven-gated-active-learning). **During the hackathon** I developed and evaluated the net-correction allocation, controlled comparisons, guarded fourth seat, forward replay, transfer tests and submission package with extensive AI assistance. AI coding assistants helped design, implement, run, audit and document experiments and prepare the presentation. No external pretrained model is used for the decisions.
- Software includes Python, NumPy, SciPy, scikit-learn, threadpoolctl and h5py. Presentation tools include Pillow, ReportLab, FFmpeg and synthetic English narration via edge-tts.
