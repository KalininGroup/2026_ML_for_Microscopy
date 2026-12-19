# What can I reproduce from a clean clone?

[Home](README.md) · [Task directory](tasks/) · [Older layouts](SOURCES.md#reproduction) · [Submit](SUBMISSION.md)

**18 December 2026.** The checkout is a collection of task code, evidence and handoffs. Some headline results depend on experiments kept outside Git. A complete task page does not certify a runnable release.

## Quick checks

Use Python 3.10 or later in the repository root with assertions enabled. These commands need only the standard library and local files.

```sh
python3 -B tools/reproduce.py 1.1 1.8 1.2 2.3 3.22 --details
python3 -B tools/reproduce.py --all
python3 -B tools/reproduce.py --frane
python3 -B tools/board.py --check
python3 -B -m unittest discover -s tools
python3 -B tasks/3.8/research/replay-1217/check.py
```

The first command prints the five priority comparisons. The full check should report **22/22 recorded comparisons passed**. It verifies the evidence hashes and recalculates scores or decisions for Fabijan’s tasks. It then reports Frane’s packaged replays on a separate line, **20/20 packaged replays passed (Frane)**. `--frane` runs only those. Task 3.8 is a separate episode replay, with equal-task means near 46.87 and 99.93.

- [1.1 Aspirin](tasks/1.1/reproduction/) checks 64 paired seed rows. The raw runner and the three-way comparison are separate steps.
- [1.8 Mask ranking](tasks/1.8/reproduction/) checks 169 SEM cases and seven labeled volumes.
- [1.2 SICM](tasks/1.2/reproduction/) compares row schedules on two sequences. A new model requires a fresh freeze.
- [2.3 Graphene](tasks/2.3/reproduction/) scores all 60 public development cases. Blind accuracy remains unknown.
- [3.22 Virtual TEM](tasks/3.22/reproduction/) separates endpoints, automatic review and the supplemental frame check.

A passing check establishes agreement with the saved evidence for that comparison. It cannot certify the underlying measurements, independence of the test set or a leaderboard score. The [manifest](tools/replays.json) lists the expected numbers, input row counts and SHA-256 digests. The 20 compact evidence files use LF line endings for hashing. Source digests refer to the original exports before column selection or aggregation. Tasks 1.26 and 2.11 run their existing printed-table checks only.

Frane’s packs live in `tasks/<ID>/reproduction/`. The [Frane manifest](tools/frane_replays.json) gives each pack’s scope and the SHA-256 of every file, including `replay.py` and its data. Before and after each run, the runner fails on a missing, changed or unlisted file. It runs `python -IB replay.py` without arguments from an empty temporary directory, and only exit status 0 counts as a pass. Each pack checks saved evidence. Task 1.11 covers public fold metrics only. Task 1.22 checks two synthetic comparisons only. `--sources` and `--models` apply to Fabijan’s comparisons only.

To verify the derivation as well, place the exact original exports under a separate folder per task, with the basenames in the manifest. For example, put `paired_by_setting.csv` in `/path/to/exports/1.1/` and run `python3 -B tools/reproduce.py 1.1 --sources /path/to/exports`. The [projection code](tools/replay_sources.py) checks each file hash and rebuilds the compact table in memory. Different runs can agree on scores but have different file hashes. This optional mode checks the archived version exactly.

For authorized copies of the saved models, run `python3 -B tools/reproduce.py 1.2 1.21 1.25 2.5 --models /path/to/models`. It checks nine files against the hashes in the manifest without loading their contents as models. Use the same task-ID subdirectories and relative paths as the manifest. Copy each task’s files into its isolated reproduction directory before inference.

## Isolated setup

For a deeper run, open the linked recipe first. Use a fresh copy of the complete task directory outside Git. Keep the other subdirectories beside `reproduction/` because some methods import an earlier control. For example, on Linux or macOS run the following from the repository root, replacing the ID as needed.

```sh
task=1.8
scratch=$(mktemp -d)
git archive HEAD "tasks/$task" | tar -xf - -C "$scratch"
cd "$scratch/tasks/$task/reproduction"
```

Use the interpreter specified in that recipe, a separate environment and Bash on Linux unless stated otherwise. Install any listed packages before running. Only load trusted checkpoints and locally generated intermediate files. Supply organizer data under its original access conditions. Raw files, model weights, browser profiles and recordings stay outside this checkout. Run each command in a fresh directory to avoid mixing outputs. Some scripts intentionally refuse to replace results.

For older commands, run `python3 tools/prepare.py 1.8 /absolute/new/folder` with the relevant ID. This restores legacy paths only.

## Reading the audit

- **Replay** points to a verified offline calculation and a recipe for a deeper run with the specified inputs. Each recipe states which stages were actually rerun.
- **Checked** means a saved-result or arithmetic check ran. Commands in the table start inside the linked task directory.
- **Package** means the latest claim needs a separate run bundle or code revision. Earlier code may address a different question.
- **Inputs** identifies a dataset, dependency or simulator to supply. **Service** requires a hosted environment.
- **Example** covers a narrower simulation. **Evidence** points to recorded results. Neither certifies a full replay.

| Task | Scope | What to run or recover |
|---|---|---|
| <a id="task-1-1"></a>[1.1 Aspirin diffraction indexing](tasks/1.1/#reproduction) | Replay | [Recipe](tasks/1.1/reproduction/) · 664 TIFFs, cctbx and CrystFEL. Score models against the reference after freezing. |
| <a id="task-1-2"></a>[1.2 Fill missing scan lines](tasks/1.2/#reproduction) | Replay | [Recipe](tasks/1.2/reproduction/) · 590 images, starter kit and original weights or fresh training. The short check covers 206 frame records. |
| <a id="task-1-3"></a>[1.3 Predict microscopy patch choices](tasks/1.3/#reproduction) | Package | The chronological comparison runner is external. Preserve trace order and the observed prefix. |
| <a id="task-1-4"></a>[1.4 Molecular structure from AFM](tasks/1.4/#reproduction) | Inputs | Restore the experimental archive before running structure14.py in its original layout. |
| <a id="task-1-5"></a>[1.5 Predict nanoscale light emission](tasks/1.5/#reproduction) | Replay | [Recipe](tasks/1.5/reproduction/) · Fifteen organizer files. Refit all three brightness predictors. |
| <a id="task-1-6"></a>[1.6 Align multiscale tomograms](tasks/1.6/#reproduction) | Replay | [Recipe](tasks/1.6/reproduction/) · Rescore 64 saved poses on the original MRC volumes using the pinned RFI code. |
| <a id="task-1-7"></a>[1.7 Align X-ray and electron volumes](tasks/1.7/#reproduction) | Replay | [Recipe](tasks/1.7/reproduction/) · Six ZIPs and RFI. Compare eligible and control slabs at equal search budgets. |
| <a id="task-1-8"></a>[1.8 Rank segmentation quality](tasks/1.8/#reproduction) | Replay | [Recipe](tasks/1.8/reproduction/) · Two ZIPs and the public SEM dataset. Refit and export 3,756 rankings. |
| <a id="task-1-9"></a>[1.9 TEM focus and diffraction](tasks/1.9/#reproduction) | Inputs | The external TEM kit supplies score_analysis.py. Local truth and saved predictions must match. |
| <a id="task-1-10"></a>[1.10 Sample, instrument or beam?](tasks/1.10/#reproduction) | Package | The probe requires the labeled subset and kit. The exact Guard implementation is missing. |
| <a id="task-1-11"></a>[1.11 Lung basement membrane segmentation](tasks/1.11/#reproduction) | Evidence | Inspect the saved ensemble and measurement tables. These do not recreate training. |
| <a id="task-1-12"></a>[1.12 Grade silicon AFM scans](tasks/1.12/#reproduction) | Replay | [Recipe](tasks/1.12/reproduction/) · Apply seven perturbations to 40 original NHF scans. |
| <a id="task-1-13"></a>[1.13 Segment force spectroscopy maps](tasks/1.13/#reproduction) | Inputs | Use the Nanosurf example package and the clustering settings on the task page. |
| <a id="task-1-14"></a>[1.14 Reconstruct sparse force curves](tasks/1.14/#reproduction) | Inputs | Install the Nanosurf package and examples before running both reconstruction scripts. |
| <a id="task-1-15"></a>[1.15 Detect first contact on force curves](tasks/1.15/#reproduction) | Inputs | Use the matching Nanosurf force curves. Distinguish the threshold and earlier fitted comparison. |
| <a id="task-1-16"></a>[1.16 SPARE low-exposure SEM recovery](tasks/1.16/#reproduction) | Replay | [Recipe](tasks/1.16/reproduction/) · Run the self-contained synthetic example in two slots. No real frames. |
| <a id="task-1-17"></a>[1.17 Segment grains in oxide films](tasks/1.17/#reproduction) | Inputs | Resolve the local loader path and provide calibrated microscope files before segmentation. |
| <a id="task-1-18"></a>[1.18 Check atomic measurements after denoising](tasks/1.18/#reproduction) | Replay | [Recipe](tasks/1.18/reproduction/) · Ten imported experimental images and organizer code. Keep the workload at 42 alerts. |
| <a id="task-1-19"></a>[1.19 TileBac membrane image assessment](tasks/1.19/#reproduction) | Checked | [Recipe](tasks/1.19/reproduction/) · Recalculate two reported lengths from saved pixel distances and scale only. |
| <a id="task-1-20"></a>[1.20 Measure interatomic distances in STEM](tasks/1.20/#reproduction) | Replay | [Recipe](tasks/1.20/reproduction/) · Compare matched spacing means. Full training uses the separate metrology environments. |
| <a id="task-1-21"></a>[1.21 Compare agent designs for steel segmentation](tasks/1.21/#reproduction) | Replay | [Recipe](tasks/1.21/reproduction/) · Use the published split for training or replay three saved models on 20 fields. |
| <a id="task-1-22"></a>[1.22 Rank features across microscopy channels](tasks/1.22/#reproduction) | Inputs | Extract the brass data at the location used by the ranking script. |
| <a id="task-1-23"></a>[1.23 Estimate displacement and strain faster](tasks/1.23/#reproduction) | Inputs | Restore the paired images and distinguish round-trip error from the separate reference test. |
| <a id="task-1-24"></a>[1.24 Track MoS₂ defects across voltages](tasks/1.24/#reproduction) | Replay | [Recipe](tasks/1.24/reproduction/) · Rebuild the four native tables from 328 scans and check both repeats. |
| <a id="task-1-25"></a>[1.25 Locate defects from sparse STEM samples](tasks/1.25/#reproduction) | Replay | [Recipe](tasks/1.25/reproduction/) · Replay 480 paired masks on 20 images with both frozen networks. |
| <a id="task-1-26"></a>[1.26 Viral attachment](tasks/1.26/#reproduction) | Checked | Run `python3 -B results/score-check/check.py` for the printed aggregate table only. |
| <a id="task-2-1"></a>[2.1 Ferroelectric domain motion](tasks/2.1/#reproduction) | Replay | [Recipe](tasks/2.1/reproduction/) · Rebuild the forecast table from three series ZIPs and metadata. |
| <a id="task-2-2"></a>[2.2 Graphene interaction model](tasks/2.2/#reproduction) | Inputs | Supply the organizer coordinate array to the physics baseline. |
| <a id="task-2-3"></a>[2.3 Match graphene cascades](tasks/2.3/#reproduction) | Replay | [Recipe](tasks/2.3/reproduction/) · Use the pinned code and data for all three development matchers. |
| <a id="task-2-4"></a>[2.4 Recover microscope column geometry](tasks/2.4/#reproduction) | Inputs | Use the matching column simulator and scorer with the declared submission JSON and seed. |
| <a id="task-2-5"></a>[2.5 Fast TEM image simulation](tasks/2.5/#reproduction) | Replay | [Recipe](tasks/2.5/reproduction/) · Score 170 released frames with two frozen checkpoints and the organizer evaluator. |
| <a id="task-2-6"></a>[2.6 Learn symmetry-aware image features](tasks/2.6/#reproduction) | Replay | [Recipe](tasks/2.6/reproduction/) · Regenerate the spatial comparison using the pinned workshop notebook. |
| <a id="task-2-7"></a>[2.7 Simulate AFM scanning](tasks/2.7/#reproduction) | Inputs | Match the AFM simulation setup and reference before interpreting the later comparison. |
| <a id="task-2-8"></a>[2.8 Recover crystals from STEM](tasks/2.8/#reproduction) | Inputs | Supply the training parquet and run preparation, fitting and scoring in sequence. |
| <a id="task-2-9"></a>[2.9 Laser pulse heating in TEM](tasks/2.9/#reproduction) | Inputs | Read the saved tables or restore the verified heat starter before recomputing. |
| <a id="task-2-10"></a>[2.10 Simulate thermal drift in AFM](tasks/2.10/#reproduction) | Inputs | Use matching thermal drift inputs. The original comparison and later two-lag analysis use different settings. |
| <a id="task-2-11"></a>[2.11 Single-bond kinetics](tasks/2.11/#reproduction) | Checked | Run `python3 -B results/score-check/check.py` for the printed pooled arithmetic only. |
| <a id="task-3-1"></a>[3.1 Tune AC-mode AFM imaging](tasks/3.1/#reproduction) | Example | The local smoke test uses synthetic scan lines. The hosted score needs the original service. |
| <a id="task-3-2"></a>[3.2 Find defects in a simulated SEM](tasks/3.2/#reproduction) | Service | The task inventory documents practice episodes. The hosted environment is needed for execution. |
| <a id="task-3-3"></a>[3.3 Measure features in a simulated SEM](tasks/3.3/#reproduction) | Service | The request examples and tolerances do not recreate the measurement service. |
| <a id="task-3-4"></a>[3.4 RAINBOT color calibration](tasks/3.4/#reproduction) | Example | The color example is synthetic. The organizer calibration is missing. |
| <a id="task-3-5"></a>[3.5 Map tip and surface interaction energy](tasks/3.5/#reproduction) | Inputs | Supply the COPC HDF5 input and the listed Python libraries. |
| <a id="task-3-6"></a>[3.6 Estimate nanotube diameter distributions](tasks/3.6/#reproduction) | Inputs | Use the pinned nanotube kit, its scorer and an empty output directory. |
| <a id="task-3-7"></a>[3.7 Calibrate a simulated TEM instrument](tasks/3.7/#reproduction) | Example | Local instruments are synthetic. Recover the evaluation environment for mystery cases. |
| <a id="task-3-8"></a>[3.8 Automate TEM focus and probe correction](tasks/3.8/#reproduction) | Checked | Run `python3 -B research/replay-1217/check.py` for saved episodes. Full simulation requires the listed evaluator revisions. |
| <a id="task-3-9"></a>[3.9 Audit TEM-view physics](tasks/3.9/#reproduction) | Evidence | The archived defocus and thickness comparisons require matching simulation conditions for a new run. |
| <a id="task-3-10"></a>[3.10 Detect probe wear during scanning](tasks/3.10/#reproduction) | Inputs | Match the validation manifest and penalty definition to the saved review. |
| <a id="task-3-11"></a>[3.11 Find nanoparticles and align a zone axis](tasks/3.11/#reproduction) | Inputs | A running TEM twin and the sample and seed list are required for new logs. |
| <a id="task-3-12"></a>[3.12 Screenshot-only microscope control](tasks/3.12/#reproduction) | Inputs | The GUI evaluator needs an isolated display and matching placements. |
| <a id="task-3-13"></a>[3.13 Reusable microscopy skills](tasks/3.13/#reproduction) | Checked | Run `python3 -B research/replay_1217.py` for archived outcomes. This does not start the simulator. |
| <a id="task-3-14"></a>[3.14 Novelty or imaging artifact](tasks/3.14/#reproduction) | Example | Use the synthetic strength sweep. It cannot establish physical accuracy. |
| <a id="task-3-15"></a>[3.15 Faster WaveMode imaging](tasks/3.15/#reproduction) | Example | Use the shared Nanosurf example for speed comparisons in arbitrary units. |
| <a id="task-3-16"></a>[3.16 Locate the AFM tip](tasks/3.16/#reproduction) | Example | The shared Nanosurf example checks a simulated contact task. |
| <a id="task-3-17"></a>[3.17 Navigate vertical AFM surfaces](tasks/3.17/#reproduction) | Example | The shared Nanosurf example checks simulated wall geometry. |
| <a id="task-3-18"></a>[3.18 AtomFab fabrication policy](tasks/3.18/#reproduction) | Inputs | Match the AtomFab environment, target and seed to the notebook and archived run. |
| <a id="task-3-19"></a>[3.19 When to stop SEM imaging](tasks/3.19/#reproduction) | Checked | Run `python3 -B research/stability_1217.py` for the retrospective single-view comparison only. |
| <a id="task-3-20"></a>[3.20 Reliable holographic phase measurements](tasks/3.20/#reproduction) | Replay | [Recipe](tasks/3.20/reproduction/) · Replay the simulation panel using the organizer simulator and frozen policy. |
| <a id="task-3-21"></a>[3.21 TwinLitho dose optimization](tasks/3.21/#reproduction) | Inputs | Match the TwinLitho evaluation splits and calibration cost before comparing saved summaries. |
| <a id="task-3-22"></a>[3.22 Browser-based virtual TEM agent](tasks/3.22/#reproduction) | Replay | [Recipe](tasks/3.22/reproduction/) · Check saved screenshots or run the controllers on an isolated virtual display. |
| <a id="task-3-23"></a>[3.23 SEM all-in-focus surfaces and 3D models](tasks/3.23/#reproduction) | Evidence | The evaluation notes cover particular seeds. Full matched logs are needed for direct comparison. |
| <a id="task-3-24"></a>[3.24 SEM resolution, sampling and dose](tasks/3.24/#reproduction) | Evidence | Use the reported task groups and pinned evaluation conditions. The independent single-estimate check has narrower scope. |
| <a id="task-3-25"></a>[3.25 SEM autofocus and astigmatism](tasks/3.25/#reproduction) | Inputs | Restore the original focus volumes and preserve the start positions and acquisition budget. |
