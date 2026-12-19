# Find It, Measure It

**A correlative microscopy workflow that finds features, says where to measure next, and reports how far each conclusion can be trusted.**

Our answer to [challenge 1.22, *Find It, Measure It: AI-Guided Correlative Microscopy*](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.22_Find%20It%2C%20Measure%20It%3A%20AI-Guided%20Correlative%20Microscopy) (Quantum Design USA), Machine Learning for Microscopy Hackathon 3.

<p align="center">
  <a href="https://youtu.be/E8VB7lp2RZ0"><img src="docs/images/video.jpg" width="720" alt="Watch the 3-minute video: the problem, the method and the results"></a>
</p>

| Watch | Length | Language |
|---|---|---|
| **[Project video](https://youtu.be/E8VB7lp2RZ0)**: the problem, the method and the results | 3 min | English |
| [Full film](https://youtu.be/HcCc9pG9gRY): the algorithms, what we tested and what failed | 16 min | English |
| [Full film, Portuguese version](https://youtu.be/gUsC6Ctv11I) | 14 min | Portuguese |

| Read | For |
|---|---|
| **[2-page summary](docs/summary.pdf)** | the essentials |
| [Technical report](docs/technical_report.pdf) | methods, validation, results, failures and references |
| [Evidence of every conclusion](results/proof.md) | value, interval, channels, test and state, written by the program |

## Main results

**One program, three samples, 112 conclusions**, each with its own degree of certainty.

![Findings on the three samples](docs/images/findings.png)

*Data of the three samples, with features found by the program. Counts and outlines of features are hypotheses.*

**A reliable list of targets in 11 minutes of instrument time instead of 45** (*probable*).

![Instrument time to a reliable list of targets: complete scan 45 min, stopping EDS early 20 min, also interlacing the AFM lines 11 min](docs/images/time.png)

*Simulation on recorded data of one brass specimen: median of 100 random seeds, 60 s assumed per tip move.*

- **Stored positions and scales can be wrong.** On the polymer, the 15 kV SE image lies 8.89 µm from its stored position. On the wire, the AFM field declared as 60 µm is 20 µm wide (both *established*).
- **On the wire, topography follows composition.** Nb-rich areas stand 143.5 nm above the Cu matrix (*established*, interval 105.8 to 146.5 nm).
- **The program rejects its own claims.** That its measurement plan beats the complete scan was first published as probable, then lowered to *undecidable* when it did not survive a shift of the EDS map.

## Answers to the evaluation criteria

| Criterion | Brass (Cu-Zn) | PS/LDPE polymer | Nb₃Sn wire |
|---|---|---|---|
| Feature detection and segmentation | 1 pit, 9 scratches, 2 Zn-rich regions (*hypothesis*) | 43 discs, 16 soft domains, 8 scratches (*hypothesis*) | 73 Nb-rich filaments, 17 scratches (*hypothesis*) |
| EDS-supported material classification | two phases (*probable*) | EDS stays at noise level (*established*); stiffness separates the phases (*probable*) | Nb-rich areas and Cu matrix (*established*); Nb₃Sn and Nb not separable |
| Height from BSD against AFM ¹ | ours 0.43, instrument 0.45 | ours 0.84 and 0.94, instrument 0.86 and 0.94 | no BSD supplied |
| Multimodal reasoning | relief explains part of the fine SE and BSD contrast (*established*); origin of the larger patches *undecidable* | SE image and AFM field found 8.89 µm (*established*) and 4.45 µm (*probable*) from their stored positions | height follows composition (*established*) |
| Where to measure next | 121 EDS blocks, 17 AFM windows and 1 AFM frame: 2997 s at most | 1 stiffness frame (2000 s) covers the 116 open blocks; separate windows would cost 14384 s | 2 EDS blocks; no cost, dwell time missing in the metadata |
| Evidence | [brass](results/brass/proof.md) | [polymer](results/polymer/proof.md) | [wire](results/wire/proof.md) |

¹ Correlation as a fraction of the best agreement that two AFM passes allow. Brass: mean of three size bands; polymer: medium and coarse bands. The program publishes the height of the instrument and uses ours as a check.

## How it works

```mermaid
flowchart LR
    I["SE, BSD, EDS, AFM"] --> R["Register<br/>by what the images show"]
    R --> M["Materials"]
    R --> H["Height"]
    R --> F["Features"]
    M --> E[("Evidence ledger")]
    H --> E
    F --> E
    Q["Request in<br/>plain language"] --> P["Ranked, costed plan"]
    E --> P
    P --> N["Where to measure next"]
```

Each conclusion enters the ledger with its value, interval, test, the channels behind it and one of four states:

| State | Meaning | Conclusions |
|---|---|---|
| established | holds in at least 95% of the repetitions | 47 |
| probable | 70% to 95% | 12 |
| undecidable | below 70% | 10 |
| hypothesis | no test able to decide it | 43 |

A request then becomes a plan. For *"find Cu-rich regions with notable surface relief and recommend where to measure roughness"*, on the brass:

![Candidate blocks and plan on the brass](docs/images/plan.png)

*34 blocks already meet the request, 146 are open and go to the plan, 200 do not meet it.*

<details>
<summary><b>Modules of the program</b></summary>

| Step | Module | What it does |
|---|---|---|
| Load | `ingestion.py`, `config.py`, `samples/` | reads the open-format files and checks them against their metadata |
| Register | `registration.py`, `wire_registration.py`, `polymer_registration.py`, `shadow.py` | aligns the channels by what the images show, with held-out blocks as the test |
| Materials | `brass_materials.py`, `polymer_materials.py`, `wire_materials.py`, `classes.py` | separates phases with the channel that responds to them |
| Height | `geometry.py`, `wire_geometry.py`, `sensors/bsd.py` | integrates height from the four BSD quadrants and compares it with AFM |
| Features | `features.py`, `relief.py` | detects pits, scratches, regions and notable relief |
| Contrast | `contrast.py` | tests composition against relief as the origin of image contrast |
| State | `sample_state.py`, `core.py` | fuses the evidence on one grid and fills the ledger |
| Plan | `request_parser.py`, `plan.py` | turns a typed request into a ranked, costed list of measurements |
| Replay | `replay.py` | buys recorded data piece by piece to compare acquisition strategies |
| Report | `report/` | writes the HTML pages, the JSON file and its schema |

</details>

## Run it

Python 3.12, 3.13 or 3.14. The program runs locally, without network access. On 17 December 2026 we ran the three samples from a clean copy of this repository with Python 3.14 and 3.13 (Windows) and 3.12 (Linux): every report was identical to the one published in [`results/`](results).

1. Install the requirements: `python -m pip install -r requirements.txt`
2. Download the [challenge dataset](https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&dl=0). Unpack its three ZIP files and place their folders in `Datasets/`, next to this README, with these names:

   | Folder inside the ZIP | Place it as |
   |---|---|
   | `FusionScope_Hackathon_Brass_Dataset_20261202` | `Datasets/Brass` |
   | `FusionScope_Hackathon_Polymer_Dataset_20261202` | `Datasets/Polymer` |
   | `Wire_Dataset` | `Datasets/Superconducting_Wire` |

   As a check, `Datasets/Brass/data/Brass/SEM_BSD_AFM/` must exist.
3. Run a sample, or ask a question:

```bash
python -m find_it_measure_it run brass
python -m find_it_measure_it ask brass "find Cu-rich regions with notable surface relief and recommend where to measure roughness"
```

| Command | Result |
|---|---|
| `python -m find_it_measure_it run brass` | full workflow and report of one sample (`brass`, `polymer` or `wire`) |
| `python -m find_it_measure_it ask brass "..."` | the same, with a plan that answers the request |
| `python -m find_it_measure_it replay brass` | comparison of acquisition strategies, replayed on the brass data |
| `python -m find_it_measure_it deliver` | comparison of the three samples and the index page |
| `python -m pytest --data=Datasets -m "not slow"` | fast tests; without `-m "not slow"`, the full suite of 281 tests |

Each run writes `outputs/<sample>/report.html`, to read, and `report.json`, for other programs. The three samples take about five and a half minutes on an ordinary workstation; the full test suite takes about an hour. All random draws use fixed seeds.

The reports we obtained are in [`results/`](results): download the folder and open `index.html`. The synthetic studies that fixed the rules of the program, with the ideas that failed, are in [`studies/`](studies).

## Limits

- One specimen and one AFM field per material, with no external labels: validation is agreement between measurements.
- The position of the brass EDS map is undecidable, so 28.3% of its pixels have an undecidable class.
- Composition and stiffness are relative, without calibration standards.
- The program is not connected to an instrument. Time savings come from simulation on recorded data.

## Team

| Name | Role |
|---|---|
| Rodrigo Ivan Goytia Mejia | Lead Multidisciplinary Developer |
| Lorenzo Leopoldino Ansolin | Multidisciplinary Developer |
| Kenny Douglas Grzesczak | Multidisciplinary Developer |

itt-Oceaneon / UNISINOS; Emergeware Technologies

## License

[MIT](LICENSE). The license covers the code and documents of this repository. The challenge data belong to their providers and are not included.
