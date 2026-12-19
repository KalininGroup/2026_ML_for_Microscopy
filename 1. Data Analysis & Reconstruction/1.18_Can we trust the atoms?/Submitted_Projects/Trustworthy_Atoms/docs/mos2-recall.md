# Recovering diagonal atomic columns in MoS₂

On sAET series 2, projection 8, the earlier MoS₂ detector missed 273 of 828 processed-image reference columns. Its 0.16 nm separation rounded to five pixels. The initial local-maximum scan used an 11×11 square, so strong peaks suppressed weaker diagonal neighbors even when the Euclidean separation exceeded five pixels. Holding smoothing, background subtraction and the five-pixel spacing fixed while reducing the candidate radius from five to three recovered 264 matched points, with one additional false detection. Using 0.040 nm smoothing with that geometry reduced false detections to three, with ten missed columns in the old projection. The established detector retains its default window.

The experimental two-scale path independently generates candidates with 0.028 and 0.040 nm smoothing. It finds one-to-one correspondences within one native pixel, then averages the agreed coordinates. The maximum-window half width is the largest integer no greater than the minimum Euclidean separation divided by √2, with a radius of at least one pixel. The final Euclidean separation test remains in force in each candidate pass.

## Experimental validation

The external archive contains experimental ADF-STEM V:MoS₂ on a Nion MACSTEM at 60 kV. We use the authors’ exported model-generated `All coordinates` as an independent scoring reference in the sense that it was produced by a separate detection pipeline. It can contain missing or misplaced labels. There was no manual adjudication. Exported coordinates are row and column in the label grid. Convert them to native ADF x,y using the ratio of the two published pixel scales and check their stated origins. The four-pixel image exclusion and two-pixel matching radius are fixed. Views from the same experiment are dependent. [Archive](https://zenodo.org/records/10798656) · [Acquisition and annotation method](https://pmc.ncbi.nlm.nih.gov/articles/PMC466940/)

The single-scale geometry variant was frozen before the low-loss panel was scored. It increased recall there and also increased unmatched predictions. The low-loss experiments then served as development for the two-scale rule. The rule was committed before scoring the separate core-loss archive. Both archives are pinned to their published MD5 sums.

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_recall \
  --archive data/raw/MoS2-V-AE-defects_coreloss.zip --out outputs/mos2-geometry-holdout
```

## Results

| Panel and method | Matched | Unmatched predictions | Missed references | Recall |
| --- | ---: | ---: | ---: | ---: |
| sAET projection 8, previous | 555 | 6 | 273 | 67.03% |
| sAET projection 8, geometry | 818 | 3 | 10 | 98.79% |
| sAET projection 8, two scales | 812 | 3 | 16 | 98.07% |
| Low-loss development, previous | 9,641 | 880 | 12,910 | 42.75% |
| Low-loss development, geometry | 10,397 | 1,345 | 12,154 | 46.10% |
| Low-loss development, two scales | 10,261 | 853 | 12,290 | 45.50% |
| Core-loss holdout, previous | 30,577 | 2,157 | 37,117 | 45.17% |
| Core-loss holdout, geometry | 32,699 | 2,068 | 34,995 | 48.30% |
| Core-loss holdout, two scales | 30,777 | 1,534 | 36,917 | 45.46% |

The holdout contains 68 labelled views across eight experiments. Array slices without matching metadata are padding and excluded. Both revised methods improve pooled holdout recall and reduce unmatched predictions. The two-scale method is the conservative MoS₂ candidate: it reduces unmatched predictions in all eight held-out experiments, with increases on two individual views. The geometry variant improves the number of matches in each experiment and increases unmatched predictions in two experiments. Its development-panel unmatched count also rises. The two-scale method's higher pooled recall coexists with lower recall in five holdout experiments. Results bound what can be claimed from this reference and do not establish a per-frame guarantee.

## Strong contrast on three rings

Of the 227 candidates accepted by the original screen and rejected by the
balanced screen, 210 matched a released reference coordinate with unrestricted
interior recovery. Among those 210, 157 exceeded 130° while meeting both the
nearest-anchor and outer-ring thresholds, 23 missed only the distance threshold
among these three checks, six missed only the outer contrast threshold, 17
missed both angle and distance, and seven missed both angle and outer contrast.
The candidate-level audit is in
[mos2-contrast-rejected-candidates.csv](../results/mos2-contrast-rejected-candidates.csv).
Its match flag is from the unrestricted run. Final metrics use a fresh one-to-one
assignment for each method and image.

The optional contrast branch retains the original geometric limits, including
the 135° maximum angle and 0.015 nm maximum neighbor-distance standard deviation.
It requires normalized contrasts of at least 0.50, 0.28 and 0.05 at radii of
0.065, 0.09 and 0.115 nm, respectively, and at least 0.147 nm to the nearest
anchor. The thresholds were selected on the 68 previously seen core-loss frames.
On those frames, matched predictions rose from 31,236 to 31,252 across 13 frames.
The unmatched count remained 1,477 overall and was unchanged on every frame.
Of the 210 matching candidates, 194 remain excluded. The released coordinates
are model-generated and can miss or misplace real columns.

For a separate frozen check, experimental panels d and e from the
[Hong et al. ADF-STEM figure](https://commons.wikimedia.org/wiki/File:MoS2_antisites.jpg)
were scored with visible centers transcribed before running the detector. Other
panels from the publication had already been used. Both rules scored 25 matches,
zero unmatched predictions and 18 misses. These two crops supplied no evidence
of transferred recall gain, and the visual transcription has no expert
adjudication. The open [Javed et al. archive](https://doi.org/10.5281/zenodo.19482837)
provides real ADF-STEM TIFFs and pore measurements. The published annotation
description covers pore measurements and does not establish a complete
column-by-column reference. No suitable public expert reference was verified.

```bash
PYTHONPATH=src python -m atoms_challenge.mos2_recall --contrast-screen \
  --archive /path/to/coreloss.zip --out outputs/mos2-contrast-core
PYTHONPATH=src python -m atoms_challenge.mos2_visual --contrast-screen \
  --figure /path/to/MoS2_antisites.jpg --annotations results/mos2-antisites-de-visual.json \
  --out outputs/mos2-contrast-fresh
```

## Recovery using even neighbor spacing

Of the 194 remaining candidates that matched in the unrestricted run, 171
exceeded a 130° neighbor gap, 133 exceeded a radial standard deviation of
0.009 nm, 104 had wide-ring contrast below 0.05, 34 were closer than 0.15 nm
to the nearest anchor, and 13 had outer-ring contrast below 0.10. These groups
overlap. The [candidate audit](../results/mos2-shell-rejected-candidates.csv)
includes the 194 matching and 17 unmatched candidates.

The optional `--shell-screen` adds a branch requiring radial standard
deviation at most 0.009 nm, normalized contrast of at least 0.20 at 0.09 nm,
and nonnegative contrast at 0.115 nm. The original 0.065 nm contrast, 135°
angular limit and 0.19 nm farthest-anchor limit still apply. Thresholds were
selected on the core-loss panel. The balanced and strong-contrast modes are
available for comparison.

| Panel | Frames | Matches before → after | Unmatched before → after | Misses after |
| --- | ---: | ---: | ---: | ---: |
| Core-loss, used to select thresholds | 68 | 31,252 → 31,279 | 1,477 → 1,477 | 36,415 |
| Low-loss, no threshold changes | 18 | 10,574 → 10,578 | 930 → 930 | 11,973 |
| Previously unscored panel a crop, no threshold changes | 1 | 7 → 7 | 0 → 0 | 13 |

The unmatched count was unchanged on every frame. Of the 194 matching
candidates in the audited subgroup, 167 remain excluded. Both archives use the
authors' model-generated coordinates, and low-loss had been used for earlier
versions of the detector. Panel a was scored with an assistant's visual
transcription created before inference. Other panels of the same acquisition
publication had been evaluated previously. [Source figure](https://commons.wikimedia.org/wiki/File:MoS2_antisites.jpg)

No public fresh test set with verified exhaustive expert annotation was
found. Wu et al. hand-labeled 55 training instances; the published workflow
uses a CNN ensemble to locate sites. The sAET reference includes S sites
derived with atom flipping and has already been used in this project.
[Wu et al.](https://www.nature.com/articles/s41524-026-02025-w) ·
[sAET data and methods](https://www.physics.ucla.edu/research/imaging/sAET/)

Use the archive and figure commands above with `--shell-screen`. For the new
figure crop, use `results/mos2-antisites-a-visual.json`.

## Recovery of separated peaks with weak wide-ring contrast

Of the 167 remaining model-matched candidates, 144 exceeded a 130° neighbor
gap, 133 exceeded a neighbor-distance standard deviation of 0.009 nm, 63 had
0.09 nm ring contrast below 0.20, and 46 had negative 0.115 nm ring contrast.
These groups overlap. The [candidate audit](../results/mos2-isolated-rejected-candidates.csv)
includes the 167 matched and 17 unmatched candidates.

The optional `--isolated-screen` adds a branch requiring at least 0.16 nm to
the nearest anchor, at most 0.009 nm neighbor-distance standard deviation,
and normalized contrast of at least 0.10 at 0.09 nm and −0.05 at 0.115 nm.
The original inner contrast and geometry still apply. The branch now also
requires the 0.023 nm smoothing sigma to span at least one pixel. This sampling
guard was added after the initial frozen transfer result.

| Evaluation | Frames | Matches before → after | Unmatched before → after |
| --- | ---: | ---: | ---: |
| Core-loss, used to select contrast and geometry thresholds | 68 | 31,279 → 31,290 | 1,477 → 1,477 |
| Low-loss, frozen thresholds | 18 | 10,578 → 10,583 | 930 → 930 |
| Re:MoS₂ sAET series 1, first frozen check before sampling guard | 13 | 10,131 → 10,131 | 580 → 583 |
| Re:MoS₂ sAET series 1, recheck with sampling guard | 13 | 10,131 → 10,131 | 580 → 580 |

The guarded branch leaves 156 of the audited 167 candidates excluded. Unmatched
counts stayed unchanged on every core-loss and low-loss frame. The low-loss
archive was used for earlier detector development. The sAET comparison uses a
different instrument (Nion UltraSTEM 100) and scores raw views against peaks
extracted from processed images. The first transfer check exposed a precision
regression against that reference. The guarded recheck measures abstention by
the added branch at the 0.03434 nm/pixel sampling, not transferred recall.
[sAET dataset and acquisition](https://www.physics.ucla.edu/research/imaging/sAET/)

No fresh public reference with verified exhaustive expert annotation was
found. AtomID-Net used Findfoci and Gaussian refinement and omitted weak sulfur
from annotation. STEM2Crystal-Bench pairs its real MoS₂ example with a canonical
unit cell and reuses the Hong figure rather than providing image-level expert
marks. [AtomID-Net methods](https://onlinelibrary.wiley.com/doi/10.1002/smsc.202300031) ·
[STEM2Crystal-Bench data card](https://huggingface.co/datasets/gary23ai/STEM2Crystal-Bench)

```bash
PYTHONPATH=src python -m atoms_challenge.mos2_recall --isolated-screen \
  --saet-dir /path/to/saet --saet-cohort 1 --out outputs/mos2-isolated-saet1-guarded
```

## Audit of the 156 remaining matches

The [candidate audit](../results/mos2-narrow-candidate-audit.csv) lists every
candidate's frame, position, matched reference position and localization error
in the unrestricted run, measured geometry and contrast, failed checks for
both branches, and final disposition. It also includes the 17 unmatched
controls previously rejected by the isolated screen. Of the 156 matched
candidates, 133 exceeded 0.009 nm neighbor-distance standard deviation,
126 were closer than 0.16 nm to their nearest anchor, 22 had wide-ring
contrast below −0.05, and 13 had 0.09 nm ring contrast below 0.10. These
counts overlap.

The optional `--narrow-screen` adds a branch for a sharp peak supported at
short radius. It requires normalized contrast of at least 0.46 at 0.045 nm
and −0.05 at 0.115 nm, a nearest anchor at least 0.155 nm away, and a radial
standard deviation of at most 0.011 nm. The original geometric and inner
contrast screen still applies. The branch inherits the requirement that the
smoothing sigma span at least one pixel. Its thresholds were selected on the
core-loss frames. Of the 156 candidates, 25 were recovered and 131 remain
excluded. All 17 unmatched controls stayed excluded.

| Evaluation | Frames | Matches before → after | Unmatched before → after | Misses after |
| --- | ---: | ---: | ---: | ---: |
| Core-loss, used to select thresholds | 68 | 31,290 → 31,315 | 1,477 → 1,477 | 36,379 |
| Low-loss, frozen thresholds | 18 | 10,583 → 10,588 | 930 → 930 | 11,963 |
| Previously unscored Hong upper crop, frozen thresholds | 1 | 9 → 9 | 0 → 0 | 3 |

Matched counts rose on 20 core-loss frames and five low-loss frames.
Unmatched counts were unchanged on every frame. The archives supply
model-generated labels and the low-loss panel was involved in earlier detector
development. The upper crop is outside the earlier Hong scoring regions and
its visible centers were visually transcribed by the assistant before running
the detector. [Source figure](https://commons.wikimedia.org/wiki/File:MoS2_vacancies.jpg)

No fresh public data with verified full expert annotation were identified. The
ion-irradiation archive publishes pore measurements with ADF-STEM TIFFs, and
the phase-evolution study publishes experimental image panels and selected
intensity profiles. Neither description establishes a complete column coordinate
reference. [Irradiation archive](https://doi.org/10.5281/zenodo.19482837) ·
[Phase evolution study](https://doi.org/10.1039/D5RA02532J)

Use the archive and figure commands above with `--narrow-screen`. For the new
figure crop, use `results/mos2-hong-upper-visual.json` and the Hong vacancies
figure.

## Audit of the remaining 131 matches and short-ring uniformity

The [candidate audit](../results/mos2-uniform-candidate-audit.csv) lists every
candidate's image and reference position, prior rejection checks, and disposition
under both new branches. It retains the 17 unmatched controls. On the first
branch, 73 of the 131 previously matched candidates exceeded the short-ring
spread threshold, 49 missed the 0.09 nm contrast threshold, 23 exceeded the
radial-spread limit, and eight missed the wide-ring contrast threshold.
These categories overlap.

The optional `--uniform-ring-screen` uses the normalized difference between
the upper quartile and mean around the 0.045 nm ring. A small difference
supports the interpretation of a rounded local peak. The first branch
requires this difference at most 0.09, outer contrast at least 0.20, wide
contrast at least −0.10, nearest anchor at least 0.145 nm away and radial
standard deviation at most 0.014 nm. The second branch allows short-ring
spread at most 0.14 and outer contrast at least 0.10 when the nearest
anchor is at least 0.155 nm away and radial standard deviation is at most
0.010 nm. Both retain the original contrast and geometric checks and
require a smoothing sigma of at least one pixel. Thresholds were selected
on core-loss; low-loss and the new Wu crops were run with frozen thresholds.

| Evaluation | Frames or crops | Matches before → after | Unmatched before → after | Misses after |
| --- | ---: | ---: | ---: | ---: |
| Core-loss, previously used for threshold selection | 68 | 31,315 → 31,349 | 1,477 → 1,477 | 36,345 |
| Low-loss, frozen thresholds, previously used in development | 18 | 10,588 → 10,597 | 930 → 930 | 11,954 |
| Wu et al. raw frame 0, separate acquisition, prominent visual centers only | 2 | 8 → 8 | 1 → 1 | 5 |

The unmatched count was unchanged on every core-loss and low-loss frame.
Of the audited 131 candidates, 34 were recovered and 97 remain excluded.
Reinstating the entire original-screen prediction set increases matches to
31,446 and unmatched predictions to 1,494. Thus accepting the entire
remainder would recover 97 matches at the cost of 17 additional unmatched
predictions against these model-generated references.

The Wu check used two nonoverlapping crops from the first raw HAADF-STEM
frame. The archive prefix contained the full first frame and its native
0.0078125 nm pixel calibration. The visual reference covers conspicuous
centers and was transcribed before scoring. The unmatched prediction could
be a weak unlabeled column. The authors describe the linked data as example
STEM images for their inference notebook, and describe hand labels for
55 classifier training sites. Neither source establishes a complete
expert test reference. No suitable public expert reference was verified.
[Raw stack and notebook](https://github.com/zijiewu3/MoS_NW_AFC) ·
[Acquisition and data methods](https://www.nature.com/articles/s41524-026-02025-w)

To reproduce the Wu comparison from the complete source stack:

```python
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from atoms_challenge.mos2_recall import run
from atoms_challenge.smbfo_rescue import interior

annotations = json.loads(Path("results/mos2-wu-visual.json").read_text())
with ZipFile("20250311-Exp-012-ADF-stack.ndata1") as source:
    with source.open("data.npy") as data:
        frame = np.load(data, allow_pickle=False)[annotations["frame"]]

assert sha256(frame.tobytes()).hexdigest() == annotations["frame_sha256"]
views = []
for crop in annotations["crops"]:
    x, y = crop["origin_xy"]
    height, width = crop["shape"]
    image = frame[y:y + height, x:x + width]
    views.append((f"{x}-{y}", image, interior(crop["xy"], image.shape), annotations["pixel_nm"]))
run(views, "outputs/mos2-uniform-wu", anchor=True, weak_repair=True,
    interior_repair=True, screen_interior=True, strict_screen=True,
    balanced_screen=True, contrast_screen=True, shell_screen=True,
    isolated_screen=True, narrow_screen=True, uniform_ring_screen=True)
```
