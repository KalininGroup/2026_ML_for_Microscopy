# TEM-view at the Machine Learning for Microscopy Hackathon 3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/00_starter.ipynb)

Copyright © 2026 Roberto dos Reis. All Rights Reserved.

**December 15–17, 2026, hybrid.** (https://kaliningroup.github.io/mic_hackathon_3/)

TEM-view is a digital twin of a transmission electron microscope. Its images, diffraction patterns, Ronchigrams
and spectra are computed from the instrument's physics, and every setting can be scripted from Python. The public
exhibit runs at https://advanced-em.github.io/TEM-view/. This kit runs the same simulator headless (in Colab or
on a laptop) and poses five problems. Their results also make the twin better.

| # | Challenge | You deliver | Scored by | Notebook |
| --- | --- | --- | --- | --- |
| 1 | [Twin vs. reality](challenges/01-twin-vs-reality/README.md) | an instrument profile fitted to data, and where the simulation and reality disagree | exact parameter errors (mystery instrument) + jury (real data) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/01_twin_vs_reality.ipynb) |
| 2 | [Automatic alignment](challenges/02-auto-alignment/README.md) | `align(tem, task)` for TEM focus and stigmation, and for a probe corrector on the Ronchigram | true optics on secret seeds, with an acquisition budget | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/02_auto_alignment.ipynb) |
| 3 | [Analysis against known truth](challenges/03-analysis-ground-truth/README.md) | CTF and diffraction measurements from simulated data at four doses | errors against the known answers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/03_analysis_vs_truth.ipynb) |
| 4 | [Physics audit](challenges/04-physics-audit/README.md) | reproducible evidence that the twin is wrong somewhere, and what is right | jury: physical significance and evidence | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/04_physics_audit.ipynb) |
| 5 | [Sample, instrument or beam?](challenges/05-sample-instrument-beam/README.md) | the origin of what changes in 90 TEM series | macro-F1 on hidden labels, with the specimen-independent cases counted twice | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/05_sample_instrument_beam.ipynb) |

## Start

Open [`notebooks/00_starter.ipynb`](notebooks/00_starter.ipynb) in Colab (the badge at the top). Its first cell installs Node.js
(the simulator's runtime) and clones TEM-view at the hackathon's pinned version (`TEMVIEW_COMMIT`), then this
kit. To run locally instead:

```bash
git clone https://github.com/Advanced-EM/TEM-view.git && git -C TEM-view checkout $(cat TEM-view-hackathon-2026/TEMVIEW_COMMIT)
# with Node.js 20+ and Python 3.10+ (numpy, matplotlib):
cd TEM-view-hackathon-2026/notebooks && jupyter lab
```

The kit applies its TEM-view fixes (`kit/temview_kit/patches/`) to that checkout the first time it connects.

```python
import temview_kit as tk
tem = tk.connect()
tem.set(mode="tem", specimen="au", kV=200, defocus_nm=-60)
acq = tem.acquire()            # arrays + calibration
tem.profile()                  # the instrument: Cs, Cc, energy spread, calibrations, ...
```

The kit adds three things to TEM-view's Python client (`tools/temview-py`):
- the instrument profile: `profile`, `set_profile`, `use_preset`, `profile_fields`;
- `fit_ctf_image()`, TEM-view's CTF fitter, which runs on any image;
- `Sealed`, the restricted microscope the challenge-2 scorer hands to submissions.

TEM-view itself is used unchanged.

## How your work flows back

Results that improve the twin go to TEM-view after the event, with credit:
- calibrated instrument profiles and the discrepancies found (challenge 1);
- alignment algorithms, as examples (challenge 2);
- better fitters, to TEM-view's analyses and the emskills skills they use (challenge 3);
- physics fixes (challenge 4).

Open an issue with the "hackathon" label, using the templates "Twin vs. reality discrepancy" or "Physics bug".

## License and data

> The kit and the hackathon are under the [TEM-view hackathon license](LICENSE.md).
> TEM-view's code stays under its own terms (PolyForm Noncommercial 1.0.0). The hackathon license lets participants run and modify it for the
> event and publish their results, and contributions sent back are licensed to the TEM-view project.

All data in this kit is simulated by TEM-view. No personal data is included.
