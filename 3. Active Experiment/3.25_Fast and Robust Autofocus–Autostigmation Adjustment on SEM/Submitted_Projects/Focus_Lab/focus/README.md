# Travel Limits

> This folder holds the first submission package for Agreement. The current report is [docs/Travel-Limits-3.25.pdf](../docs/Travel-Limits-3.25.pdf). The video and two-page summary here predate it. The video says PPO reaches more correct stops by image 20. That comparison counted Agreement's correct stops at request 20 of a run allowed 25 requests. With a 20-request cap from the start, Agreement stops at the target in 74.72% of runs and PPO in 48.49%. [Why the two numbers differ](../studies/README.md#reaching-the-setting-and-stopping-there)

**When should a scanning electron microscope trust a neural correction?**

[Replay a success and a failure](Replay.html) · [Explore 40 volumes](Results.html) · [Check the signal on a second dataset](Direction.html) · [Read the two-page report](Scientific%20summary.pdf) · [Watch the 98-second video](Project%20video.mp4)

Rohitdutt Pujari · ML for Microscopy Hackathon 3 · [Challenge 3.25](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/3.%20Active%20Experiment/3.25_Fast%20and%20Robust%20Autofocus%E2%80%93Autostigmation%20Adjustment%20on%20SEM/3.25_README.md)

A controller has 25 image requests to find the expert focus and both stigmator settings. It can reach the right focus and still stop at the wrong combination of stigmators. I tested a simple rule. Find a local focus peak first. Compare the directional texture of the images on either side. Accept a proposed neural jump along a stigmator axis only when both estimates agree on its sign. Otherwise search locally. Change one control at a time.

## What changed

I tested all 25,346 starting settings in 40 recorded SEM-FASTGym volumes. For each test volume I withheld its entire acquisition date during training. The table gives equal weight to each volume. It averages three training seeds where applicable.

| 25 requests, held-out dates | Exact stop | Exact without any simulated frame | Mean requests |
|---|---:|---:|---:|
| Earlier controller, neural step first | 80.50% | 59.30% | 22.24 |
| Focus first, optical direction alone | 80.12% | 70.38% | 21.23 |
| Focus first, accept every proposed jump | 83.79% | 70.38% | 21.45 |
| **Focus first, check agreement** | **84.24%** | **72.45%** | **21.26** |

**What deserves credit?** The full change gained 3.74 percentage points and saved 0.97 requests on average. Checking agreement accounted for a much smaller improvement of 0.45 points over taking every proposed jump. A separate [matched comparison](analysis/agreement/Protocol.md) kept jump frequencies and sizes comparable and shuffled which settings received them. Agreement gained 0.60 points over that comparison, with a positive difference on all seven dates. The exact calculation averages all uniform reassignments within each group.

The original optical-only test [missed its criterion](analysis/focus/decision.json). Agreement was a planned secondary variant. Its follow-up test used the same recordings. These are development results. No specimen-level split has been verified.

## Four checks that affect the decision

1. **Would I use fewer images?** On the authors' five volume folds at a cap of 25, agreement reached 85.00% versus 66.12% for their PPO agent. PPO used 19.52 requests on average versus 20.93. By image 20, PPO had already stopped correctly in 48.49% of cases versus 40.30% for agreement. At a cap of 50 the earlier controller won, 91.75% versus 90.76%. [Compare policies](results/focus/comparison.csv).
2. **Where does it break?** The new controller improved on 36 of 40 volumes and six of seven dates against the earlier controller. On volume 24, success fell from 79.20% to 52.86%. On volume 14, both methods failed on nearly four in five starts. [Inspect failure types](results/focus/failures.csv).
3. **What happens when the magnification changes?** Holding out both the test date and its magnification during training raised the comparison from 76.38% to 81.06% for agreement. This separate test used one seed and 33 volumes with recorded magnification. [See the split](code/dual.py).
4. **Can the cue transfer?** Of 130 DeepFocus test pairs, 29 straddled focus. They cover 20 distinct commanded offsets. The calibrated cue got both signs right at 19 of 20 offsets. The original axis map failed on these images. The complete controller has only run in offline replay. [See the repeated offsets and controls](analysis/external/README.md).

## A calibration result worth testing on a new microscope

When the image and control axes might be mirror images, a single reference direction leaves two possible mappings. On the DeepFocus calibration archive, two nearly perpendicular corrections gave a mean direction cosine of 0.875 versus 0.654 for two nearly parallel or antiparallel corrections. Both fits used two labelled image pairs. The advantage disappeared when I supplied the orientation convention from the remaining training data. [Try the geometry](Calibration.html) or [inspect the two calculations](analysis/external/Geometry.md). This retrospective check has no bearing on the headline success rate.

## Try it locally

Extract the ZIP before opening the HTML files. They work offline in a browser. Start with [Replay](Replay.html), advance one image at a time, then open the failure case. The [video transcript](Transcript.md) and [captions](Narration.srt) are included.

With Python 3.12, run these checks from this folder. They use the standard library and require no network access.

```sh
python -I -B check.py --paths
python -I -B compare.py
python -I -B stability.py
```

The first command verifies the file hashes and re-scores 152,076 controller traces. The second checks 152,076 archived PPO paths and the separate sign table. The third compares training seeds and convergence warnings.

To rerun the controller from the supplied image features, install the [tested dependencies](requirements.txt) in a local environment.

```sh
python -m pip install -r requirements.txt
python -I -B explain.py
python -I -B reproduce.py --volume vol_14 --start 2 0 0
python -I -B reproduce.py --volume all --rule agreement
python -I -B reproduce.py --volume all --rule combined
```

Each command compares newly generated paths with the saved runs. The default is seed 325. Repeat with `--seed 326` and `--seed 327` for the other two fits. A single seed will differ from the three-seed table above. See [methods and reproduction](analysis/Methods.md) for raw-image checks, training and the matched experiment.

## Sources and scope

[SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) supplied recorded grids, the simulator and reinforcement learning baseline. [DeepFocus](https://doi.org/10.1038/s41467-024-45042-3) established paired defocus as prior work. [Literature decisions and Valency logs](analysis/Literature.md) explain what I checked. [Provenance](analysis/Provenance.md) covers pre-event work, code changes, data licenses, AI assistance and limitations.

The controller receives measured image features, relative moves and a request budget. It receives no target offsets, absolute positions, boundary locations or specimen labels. The evaluator alone sees the answer. The demonstration uses recorded and simulated images. It does not control hardware.
