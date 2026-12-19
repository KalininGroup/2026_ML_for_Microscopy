# AFM Trust Score

**Is it surface, or is it noise?** A 0-100 quality score for atomic force microscopy (AFM) scans, with a separate tip-wear indicator.
ML for Microscopy Hackathon 3, challenge 1.12 (Data quality, Nanosurf).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roanenicki/afm-trust-score/blob/main/AFM_Trust_Score.ipynb)

The tip passes over every point twice, at different times. Relief repeats; noise that varies in time does not.
The score is built on that fact, so it is not trained on real scans, and every point lost has a stated reason.

## Two answers for two questions
| Question | Use | Why |
|---|---|---|
| Can I trust this image? Are these settings better? | **Trust score** (0-100) and the noise in nm | falls with noise, line jumps, ripple, scars and slow feedback |
| Is my tip wearing out? | **Tip indicator** | a blunt tip changes both passes alike, so the score hardly sees it; the repeatable grains get wider in both directions |

**How to use them:** compare scans of the same sample, at the same size and pixel size. A smoother sample gives a lower
score on the same instrument, so scores of different samples are not comparable.

**Two-page summary:** [AFM_Trust_Score_writeup.pdf](AFM_Trust_Score_writeup.pdf)

## Results in short
![One real scan, damaged in known ways](results/examples.png)

- **40 Nanosurf scans:** scores from 84.5 to 91.4. Trace and retrace correlate at 0.83 to 0.94; noise is 51 to 74 pm.
- **No tip wear:** grain width changes by less than 5% along each series. A simulated 20 nm tip raises it by 22% and is
  flagged on five scans out of five, while the score does not move.
- **A lead for Nanosurf:** in two of the four sessions, grains are stretched along the scan lines, the passes are further apart
  and the repeatable roughness is about 22% lower. This is the signature of a slow feedback, and it follows the detector
  calibration stored in the files. Four sessions only: a lead, not a proof.
- **Against the best simple rival** (300 simulated scans): 0.78 against 0.69 on raw images, no significant difference once
  line jumps are removed.
- **Claude** names the defect in 87% of 140 simulated scans without training; a decision tree trained on 560 scans reaches 98%.

![Four sessions compared with the detector calibration](results/sessions.png)

## See the results
They are in [`results`](results): figures, tables, Claude's answers and [`RESULTS.md`](results/RESULTS.md).
You do not need to run anything.

## Run it again
**Colab:** open the badge, store your Claude key as a secret named `ANTHROPIC_API_KEY` (key icon, notebook access on), then
*Runtime > Run all*. The notebook uses one exact commit of this code (`74eb791`) and downloads the 40 scans (720 MB). The key is optional.

**On a computer:**
```
pip install -r requirements.txt
pip install streamlit pytest
streamlit run app.py     # upload .nhf files
pytest                   # checks
```

**In Python:**
```python
from afm_trust import load_nhf, score, tip_check
a, b = (load_nhf(p) for p in ("Bob_A_1.nhf", "Bob_C_26.nhf"))
first, last = (score(s["forward"], s["backward"]) for s in (a, b))
last["score"], last["noise_rms"], last["flags"]
tip_check(last, first)          # widening of the grains since the first scan
```

## Files
| File | Role |
|---|---|
| `AFM_Trust_Score.ipynb` | the whole study, start here |
| `afm_trust.py` | reading, score, tip indicator, pictures |
| `simulate.py`, `experiments.py` | scans with a known truth, controlled damage, ablation, intervals |
| `claude_judge.py` | Claude names the defect; it never changes the score |
| `agent.py` | Claude tunes a virtual microscope, against classical methods and a random control |
| `report.py` | writes the numbers of the run |
| `sessions.py` | compares the four sessions with the settings stored in the files |
| `app.py` | Streamlit app |

## Limits
- **Repeatable does not mean true.** Anything tied to position repeats in both passes: tip shape, double tip, scanner
  non-linearity. Separating these from the surface needs repeated scans and another scan angle.
- The weights were set by hand on simulated scans, and the simulated tests use the same simulator.
- A truly periodic sample is marked as ripple. A single part can only lower the score so far (scars alone: 29% at most).
- No expert labels were available for the real scans.

## Credits
Data: Nanosurf (Héctor Corte-León, Hans Gunstheimer). File reading: [NSFopen](https://pypi.org/project/NSFopen/), MIT.
Code written during the hackathon, mostly by Claude (Anthropic) under the direction of Bleriot Hyonta. MIT licence.
