# S1 solver: one focused, Nyquist-sampled, sufficiently dosed SEM image

A solution to the `sem_resolution_dose` challenge (tasks S1-a, S1-b, S1-c) of the
[ML in Microscopy Hackathon 3](https://github.com/christophys/MLM3_Challenges): given a target resolution and a high
tension, acquire one image of the gold-on-carbon specimen on the GeminiSEM 500 twin that has that resolution, is
sampled at Nyquist and has a gold/carbon contrast-to-noise ratio of at least 5, in as little instrument time as possible.

The solver focuses, corrects astigmatism, aligns the aperture and centres the stigmators from image pairs alone. It
uses only SmartSEM `Get` / `Set` / `Execute` / `Grab` calls and never reads the twin's hidden state.

**Watch the video** (2 min 51 s):

[![Watch the video: SEM autopilot, before and after alignment](solver/S1_thumbnail.png)](https://youtu.be/_wbTejAYvkI)

**Read the report first:** [solver/S1_REPORT.pdf](solver/S1_REPORT.pdf) (two pages) has the results, the method with a worked
power-spectrum example, the limitations and what it would take to run on a real microscope.

## Result

All 69 verification runs passed on practice seeds (15 distinct seeds).

| Backend | Runs | Passed | Mean score | Instrument time |
|:---|---:|---:|---:|:---|
| SEM twin (option A) | 30 | 30 | 0.974 | 1.1-3.0 s |
| Challenge harness (option B) | 39 | 39 | 0.962 | 2.0-2.9 s |

The secret seeds are untested.

## Contents

| Path | What it is |
|:---|:---|
| `solver/s1_solver.py` | The solver: `solve(session, task=None)` and a command line |
| `solver/blurfit.py` | Image-only estimators: blur difference of a focus pair, image shift, contrast-to-noise |
| `solver/S1_REPORT.pdf`, `solver/S1_REPORT.md` | The report and its source |
| `solver/S1_slides.pptx`, `solver/S1_slides.pdf` | Presentation (7 slides, with speaker notes): challenge 3.24, results, method, sampling and dose, the SEM digital twin, the method in AutoScript, convergence from far out |
| `solver/README.md` | Development notes: calibration constants, guards, per-seed results, known limits |
| `solver/report/` | Scripts that produce the report's figures, and the figures |

## How to run it (for the judges)

The solver runs against either backend of the challenge with the same code:

- **Option A, the SEM twin** in the Microscopy Hackathon 3 desktop app (EDMORE). This is the default.
- **Option B, the in-process challenge harness.** No app or server needed.

It needs Python 3.12, the challenge repository and EDMORE.

> **Tested.** These steps were followed exactly, on Windows 11, in a new, empty Python 3.12 environment, with fresh
> clones of this repository, `MLM3_Challenges` and EDMORE from GitHub. The install took about 1.5 minutes. The solver then
> passed all checks on both backends, with scores matching the report: harness S1-a seed 3 scored 0.961;
> SEM twin S1-a, S1-b and S1-c seed 3 scored 0.978, 0.984 and 0.977.

### 1. Install (once)

```sh
git clone https://github.com/jwestraadt/mlm3-sem-s1-solver
cd mlm3-sem-s1-solver
git clone https://github.com/christophys/MLM3_Challenges       # the solver looks for it here
git clone https://github.com/ben-mengz/EDMORE ../EDMORE          # main branch, hackathon release v0.4.1
export EDMORE=$PWD/../EDMORE                                     # PowerShell: $env:EDMORE = "$PWD\..\EDMORE"
pip install -r MLM3_Challenges/requirements.txt
```

`MLM3_Challenges/` must sit next to the `solver/` folder: `solver/s1_solver.py` adds `../MLM3_Challenges` to the
Python path. The solver itself needs nothing beyond NumPy and Pillow, which the challenge requirements install.

### 2a. Option A: run on the SEM twin with the app

1. Start the **Microscopy Hackathon 3** desktop app (EDMORE) and open the SEM twin. It serves the SmartSEM Remote API
   on port 8300; its live page is at http://127.0.0.1:8310/, where you can watch the solver work.
   Without the app: `python -m sem_twin` in `EDMORE/vendor/sem-twin`.
2. Run one task and seed:

   ```sh
   python -X utf8 solver/s1_solver.py --task S1-a --seed 3
   ```

3. Run all three tasks:

   ```sh
   for t in S1-a S1-b S1-c; do python -X utf8 solver/s1_solver.py --task $t --seed 3; done
   ```

   In PowerShell:

   ```powershell
   foreach ($t in "S1-a","S1-b","S1-c") { python -X utf8 solver/s1_solver.py --task $t --seed 3 }
   ```

The twin is one shared instrument: run one solver at a time against it. Each run opens its own session, so the twin
needs no reset between runs. A run takes 10-40 s of wall time, of which 1-3 s is counted as instrument time.

### 2b. Option B: run on the challenge harness

```sh
python -X utf8 solver/s1_solver.py --task S1-a --seed 3 --backend harness
```

This runs in-process and takes 30-60 s of wall time per run. The harness counts its own instrument clock.

### 3. What you get

stdout is one line of JSON: the result of the challenge's own scorer, `mlm3.sem.score.score_s1`, for the last
grabbed frame. It holds `passed`, the four `checks` (resolution, sampling, dose, EHT), `resolution_nm`, `pixel_nm`,
`cnr`, `time_s` and `score`, plus the solver's final settings. For example:

```json
{"task": "S1-a", "backend": "edmore", "passed": true, "checks": {"resolution": true, "sampling": true, "dose": true, "eht": true}, "resolution_nm": 0.82, "pixel_nm": 0.9, "cnr": 8.4, "time_s": 1.6, "score": 0.974, ...}
```

- `--verbose` prints the per-stage estimates (defocus, astigmatism, alignment) to stderr.
- The final frame is saved to `runs/s1_final_<task>_seed<N>.tif`.
- `--seed` selects the specimen and the hidden misalignments. Practice seeds are below 1000; the solver does not
  depend on the seed.

### 4. From your own evaluation code

```python
import sys
sys.path[:0] = ["solver", "MLM3_Challenges"]
from mlm3.sem import open_session
from mlm3.sem.score import score_s1
import s1_solver

s = open_session("S1-b", 7)                  # option A; open_session("S1-b", 7, prefer="harness") for option B
s1_solver.solve(s, task="S1-b")              # only SmartSEM Get/Set/Execute/Grab and images; ends on the scored frame
print(score_s1(s))
```

`solve()` never reads the twin's hidden state (`Twin*` calls or `last_truth`), and it never checks which backend
it is on.

## What is not here

The development notes and the report mention `diag_*.py` scripts and log files under `runs/`. Those are
development-only (most of the diagnostic scripts read the twin's hidden state to check the solver against the truth)
and are not included in this repository.

To rebuild the PDF from `solver/`:

```sh
pandoc S1_REPORT.md -o S1_REPORT.pdf --columns=400 --pdf-engine=xelatex -V mainfont="Cambria" -V monofont="Consolas" -V mathfont="Cambria Math"
```

## Method origin and references

Estimating focus and astigmatism from two images at different focus settings is the idea of MAPFoSt [1]; automatic SEM
focusing and stigmation goes back to at least [2]. This solver uses its own, simpler estimator (a linear fit to the log
ratio of the two power spectra) and no MAPFoSt code. The GeminiSEM twin's own built-in autofocus also uses
MAPFoSt. Image shifts use phase correlation [3]; the gold/carbon split uses
Otsu's threshold [4].

1. Binding, J., Mikula, S. & Denk, W. (2013). Low-dosage maximum-a-posteriori focusing and stigmation. *Microscopy and Microanalysis* 19(1), 38-55. [doi:10.1017/S1431927612013852](https://doi.org/10.1017/S1431927612013852)
2. Erasmus, S. J. & Smith, K. C. A. (1982). An automatic focusing and astigmatism correction system for the SEM and CTEM. *Journal of Microscopy* 127(2), 185-199. [doi:10.1111/j.1365-2818.1982.tb00412.x](https://doi.org/10.1111/j.1365-2818.1982.tb00412.x)
3. Kuglin, C. D. & Hines, D. C. (1975). The phase correlation image alignment method. *Proc. IEEE Int. Conf. on Cybernetics and Society*, 163-165.
4. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. Systems, Man, and Cybernetics* 9(1), 62-66. [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)

## Acknowledgements

The literature research, the solver's design and implementation, the testing and the report were carried out with
[Claude Code](https://claude.com/claude-code) (Anthropic), an AI coding agent, under the author's direction. Thanks to
the hackathon organisers and the Berlin group for the digital twin and for making the code freely available.

## Licence

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
