# EmergeCheck

**An autonomous microscopy agent that tells a discovery from a bad measurement, and decides where to measure next.**

Our answer to [challenge 3.14, *Active Novelty Discovery vs. Quality Control*](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/3.%20Active%20Experiment/3.14_Active%20Novelty%20Discovery%20vs.%20Quality%20Control) (Yongtao Liu, Oak Ridge National Laboratory), Machine Learning for Microscopy Hackathon 3.

<p align="center">
  <img src="docs/images/video.jpg" width="720" alt="EmergeCheck project video, 2 min 48 s">
</p>

| Watch | Length | Language |
|---|---|---|
| **Project video** (_link to be added_): the problem, the method and the results | 2 min 48 s | English |

| Read | For |
|---|---|
| **[2-page summary](submission/EmergeCheck_Project_Summary.pdf)** | the essentials |
| [Main notebook](novelty_vs_quality_control.ipynb) | the agent at work, checked against the archived run |
| [Experiments](docs/experiments.md) | every study, including the ideas that were not adopted |
| [Benchmark report](results/full-revision/results.md) | all policies, scenarios and intervals |

## Main results

**Both loops below look unusual. One is a candidate for discovery, the other is a fault.** EmergeCheck scores trust and rarity separately, so a strange reading is neither chased nor discarded by default.

![A rare, wide-open loop becomes a candidate with fault score 0.00; a clipped signal is rejected with fault score 0.97; 200 measurements on one map, colored by decision](docs/images/decisions.png)

*Readings from the microscope simulator with injected faults. Right: one run on the 1.7 µm map. It found 43% of the rare regions; the mean of 20 runs on that map is 38%.*

**96% fewer accepted artifacts, with 39.3% of the rare regions found instead of 41.2%.**

![Accepted artifacts per run: 17.10 without the gate, 0.73 with EmergeCheck. Rare regions found with 200 measurements: 41.2% without the gate, 39.3% with EmergeCheck, 16.7% with a raster scan](docs/images/results.png)

*Means of 60 runs with mixed faults, 20 on each of three lead titanate (PbTiO₃) maps. Each map was tested by a model that never saw it.*

**When the run continues, the agent needs 6,139 measurements where a raster scan needs 9,867.**

![Rare regions found against measurements: EmergeCheck reaches 99.5% at call 6,139 and the raster scan at call 9,867](docs/images/coverage.png)

*Mean of 60 runs. The stopping points are measured afterwards, with the reference regions.*

- **The gate has a cost.** The difference in regions found was −1.9 points on the benchmark seeds (95% interval −7.7 to +3.8) and −6.2 points on 20 new seeds per map (−11.6 to −0.6).
- **The gate only protects against faults like those it was trained on.** Trained without clipping, it accepted 81.9% of the clipped readings instead of none. [Limits](#limits)
- **We kept the published policy when our own improvements failed the test.** One change kept more good readings, but let through 0.42 more artifacts per run, above our margin of 0.25. [Refinement study](results/refinement/results.md)

## Answers to the challenge

| The brief asks for | Our answer | Result | Evidence |
|---|---|---|---|
| Classify outliers as novelty or as noise and artifacts | a quality gate with three outcomes, then a separate rarity score | artifacts accepted per run: 17.10 → 0.73 | [benchmark](results/full-revision/results.md) |
| Fit inside an active learning loop | every reading is judged on arrival; only accepted readings teach the model | 39.3% of the rare regions in 200 measurements; raster scan 16.7% | [benchmark](results/full-revision/results.md), [raster](results/full-raster/results.md) |
| Do not waste time on artifacts | a suspect reading cannot become a candidate | artifacts flagged as novelty per run: 5.17 → 0.22 | [benchmark](results/full-revision/results.md) |
| Do not discard true novelty | inconclusive readings are set apart, not called artifacts | cost in regions found: 1.9 points, or 6.2 on new seeds | [refinement](results/refinement/results.md) |
| Use the simulator data | three recorded PbTiO₃ maps, 2,700 paired runs, training on two maps and testing on the third | same seeds and faults for every policy | [data](data/README.md) |

## How it works

```mermaid
flowchart LR
    S["Measure<br/>one point"] --> Q{"1 · Can we<br/>trust it?"}
    Q -->|reject| X["Kept in the log,<br/>out of the model"]
    Q -->|inconclusive| X
    Q -->|accept| R{"2 · Is it rare?"}
    R -->|yes| C["Candidate<br/>for follow-up"]
    R --> G["Map of expected rarity<br/>and of doubt"]
    G --> N["3 · Where next?"]
    X --> N
    N --> S
```

1. **Trust.** Eight features of the loop, such as noise, spikes, flat steps and cycles that disagree, give a fault score. Below 0.20 the reading is accepted; from 0.80 it is rejected; in between it is inconclusive.
2. **Rarity.** How far the hysteresis loop opens at three voltages. At or above the 90th percentile of the training maps, an accepted reading becomes a candidate.
3. **Next point.** A Gaussian process (Matérn 5/2) learns expected rarity from the accepted readings, and the agent goes where rarity and doubt are both high. One call in four explores the emptiest area instead.

Each measurement ends in one of four decisions, all written to the log:

| Decision | Meaning | Share of 12,000 measurements | With an injected fault |
|---|---|---|---|
| candidate | trusted and rare | 27.5% | 13 |
| accepted, common | trusted, not rare | 46.8% | 31 |
| inconclusive | not enough evidence to trust or reject | 12.0% | 103 |
| rejected | likely artifact | 13.8% | 1,314 |

*The 60 mixed-fault runs of the benchmark, 200 measurements each.*

<details>
<summary><b>Modules of the program</b></summary>

| Step | Module | What it does |
|---|---|---|
| Measure | `simulator.py` | plays back the recorded maps and injects repeatable faults |
| Describe | `signals.py` | turns each loop into features aligned by voltage |
| Trust and rarity | `models.py` | trains the quality gate and the rarity score on the training maps |
| Decide | `agent.py`, `kernels.py` | runs the loop with a fixed budget; it never sees the reference regions or the fault labels |
| Evaluate | `benchmark.py`, `coverage_cost.py` | compares the policies on the same seeds and faults |
| Stress | `unseen_fault_study.py`, `refinement_study.py`, `alert_cost_study.py` | tests the limits of the gate and possible improvements |
| Transfer | `external.py` | checks the method on an independent public PZT field |
| Report | `report.py`, `revision_report.py` | writes the tables and figures |

All modules are in [`micnovelty/`](micnovelty). The archived results are in [`results/`](results).

</details>

## Run it

Python 3.12. The simulator recordings come with the `mexpsimu` package, so there is no dataset to download. Run from the root of the repository or of the extracted [main package](submission/README.md).

1. Create and activate an environment, for example `conda create -n mexpsimu python=3.12 pip` and `conda activate mexpsimu`. A standard virtual environment also works; on Windows, keep its path short.
2. Install the pinned requirements and the notebook kernel:

```bash
python -m pip install -r requirements-lock.txt
python -m ipykernel install --sys-prefix --name mexpsimu --display-name "Python (mexpsimu)"
```

3. Run the tests and open the main notebook with the **Python (mexpsimu)** kernel:

```bash
python -m unittest discover -s tests -v
python -m notebook novelty_vs_quality_control.ipynb
```

| Command | Result |
|---|---|
| `python -m micnovelty benchmark --profile quick --revision --output results/reproduced/quick-revision` | short version of the benchmark |
| `python -m micnovelty benchmark --profile full --revision --workers 4 --output results/reproduced/full-revision` | the full benchmark; set `--workers` to your machine |
| `python -m scripts.build_readme_figures` | the figures of this page, from the archived results |

The notebook makes 200 measurements on each map with a fixed seed and checks every position and decision against the archived log. The other studies, with their commands, are in [Experiments](docs/experiments.md). The transfer check on PZT has [its own instructions](docs/external-validation.md).

## Limits

- **Faults are synthetic, and the gate must know them.** We hid one kind of fault at a time from training and measured how many of those faulty readings got through. Real instrument faults remain untested. [Unseen-fault study](results/unseen-faults/results.md)

  | Fault | In training | Hidden from training |
  |---|---|---|
  | lost contact | 0.0% | 0.0% |
  | low signal-to-noise | 10.9% | 55.7% |
  | clipping | 0.0% | 81.9% |
  | spikes | 24.0% | 90.9% |

- **Slow drift gets through.** The gate accepts most drifted readings.
- **Results depend on the map.** The agent found 67.5%, 37.9% and 12.5% of the regions on the 1.3, 1.7 and 3 µm maps.
- **The `image` channel is probably a summary of the spectra.** The simulator documents it as topography, but its values track the mean response of the full recording. The agent may therefore receive information from points it has not measured. This is an inference from the data. [Evidence](data/README.md)
- **A candidate is not yet a discovery.** Reference regions are signal patterns in recorded data, and the three maps informed earlier development. Physical origin requires new measurements on new samples.

## Team

| Name | Role |
|---|---|
| Lorenzo Leopoldino Ansolin | Multidisciplinary Developer |
| Rodrigo Ivan Goytia Mejia | Lead Multidisciplinary Developer |
| Kenny Douglas Grzesczak | Multidisciplinary Developer |

itt-Oceaneon / UNISINOS; Emergeware Technologies

## License

[MIT](LICENSE). The license covers the code and documents of this repository. The simulator recordings, the PZT data and the challenge brief belong to their providers.
