# How the program works (to explain it to the team)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and statuses are unchanged.

## The idea in one sentence
We teach the computer, pixel by pixel, what a carbide looks like; afterwards it looks at a new photo, marks the pixels
that look like carbide to it and counts what percentage they are.

## The steps (`candidates/claude_code_r2.py`)
| Step | Function | What it does |
|---|---|---|
| 1. Match brightness | `normalize` (from the starter) | Stretches the greys of each photo so that all of them go from dark to light |
| 2. Describe each pixel | `_rasgos` | 14 numbers per pixel (see below) |
| 3. Keep the position | `_rango01` | Replaces each number with its rank within its photo (*rank normalization*) |
| 4. Learn | `Metodo.fit` | Takes 8000 pixels per training photo, with their answer, and trains the *random forest* |
| 5. Measure | `Metodo.decidir` | Asks the random forest about 100 000 pixels; fraction = those that go above 0.5 |
| 6. Risk | inside `decidir` | Average of 4·p·(1−p): high if the random forest is in doubt |

**The 14 numbers:** the grey level; the grey level smoothed at 4 sizes; the strength of the edges at 2 sizes; 3 measures of curvature;
the fine detail; how much the neighbourhood varies (2 sizes); and the difference between the lightest and the darkest in a small square.

**Random forest:** 120 trees of yes/no questions ("is this pixel among the darkest in its photo?"). Each tree votes.

## The test bench (`harness.py`), so as not to cheat
- `VistaEntrenamiento`: the method can only see the answers of the training specimens.
- `correr_candidato`: it erases the name from the test photo and records the cost of each image the method requests.
- `controles`: computes the references (mean, always cheap, always expensive, chance).
- `evaluar`: **internal** mode (trains on 1 specimen, tests on 2; for experimenting) and **held-out** mode (trains on 2, tests on 1; once).

## Other pieces
- `stop_signal.py`: does the prediction move with the photo?, is the risk useful for abstaining? (P2 versus chance; P5 within each specimen)
- `extra_data.py`: allows using the full dataset, only from the training specimens.
- `sandbox.sh`: encloses the code of the other AIs (no internet, limited memory).
- `reproduce.py`, `figure_prediction.py`: tables and figures.
- `patterns.py`, `physics.py`, `physics_plots.py`: exploration with plots (they look at the answers; they are not results).

## What was added over time, in order
1. **Challenge starter:** a grey threshold (Otsu). It serves as a reference.
2. **Round of candidates:** thresholds, per-pixel random forest (MiMo), histogram regression, label-free clustering.
   The per-pixel random forest won: it is the base of the method.
3. **Switches to measure each improvement:** extra data, blend with the mean, seed, expensive view. The extra data and the
   blend did not help; the submission goes without them (`EXTRA=0`; `reproduce.py` fixes it).
4. **Rules for requesting another view or abstaining:** none beat chance. It always accepts.
5. **Tests of the weakness:** removing the rank, adding rank-free features, joining them. They were not adopted.
6. **Confirmation with 24 new images** and **tree of experiments**: no validated doubt signal.

## What the program does not do
It does not know when it is wrong, and its number depends a lot on which specimens it was trained with.
