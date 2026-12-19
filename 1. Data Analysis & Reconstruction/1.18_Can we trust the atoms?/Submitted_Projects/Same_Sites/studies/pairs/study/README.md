# Same Sites · Reproduce the pair review

**Research supplement for challenge 1.18, 15 December 2026.** The current specification is [Protocol.md](Protocol.md). The detector protocol in the evidence directory records the earlier work. The research question here concerns operator review after smoothing. The starter's original scoring task remains separate.

1. Open [Inspect pairs.html](Inspect%20pairs.html) in a browser. It works offline and shows 94 Wei fields with each detector. Compare Pair A and Pair B. Switch to the missing-endpoint question for a different test.
2. Read [Report.md](Report.md) or inspect the executed [Pair review notebook](Pair%20review.ipynb). The figure and the two examples were prepared after scoring.
3. See [Geometry.md](Geometry.md) for the argument and counterexample. The two designs, responses, model receipts and [decision](reviews/Final%20decision.md) are in reviews/.
4. [Prospective.csv](Prospective.csv) is a blank form for a future operator study. Use coded identifiers, distances in pm and original image coordinates in px. Define the coordinate convention and uncertainty measure before collection. No operator data are included.

## Verify the archive

Extract the ZIP to a short path. Keep the study and evidence folders together. Open a shell in study. Use Python 3.12 with assertions enabled. The compact CPU comparison ran on Windows with Python 3.12.12, NumPy 2.2.6 and SciPy 1.18.1. Use a fresh environment if needed.

```powershell
python -m pip install numpy==2.2.6 scipy==1.18.1
python -I -B check.py
python -I -B replay.py ../new-replay
```

Choose a new output directory for each replay. The first command after installation checks the lock, result seals, selection budgets, identities and packaged study files. The replay verifies its inputs and works from saved detector coordinates, assignments and labels. It reconstructs the pair graph, selection, scoring, sensitivity checks and tables. It copies the external crops and detector outputs, checks their hashes and rescores them. The file Replay-check.json in the new directory compares 30 arrays and tables by SHA-256. The recorded CPU replay matched all 30 on this machine. Different builds can change floating-point rounding or compressed file bytes.

The compact copy retains the original Wei images needed for display. Other archived cohorts use the label arrays and detector readouts needed for scoring. Full-resolution Sm-BFO source files, pretrained weights, original training material, licensed papers, private review inputs and raw model sessions are outside this archive. The CPU replay does not repeat detector inference or validate experimental accuracy. The scripts preflight.py and external.py document the full-input run and need the private source tree.

To rerun the analysis cells use a working copy and Jupyter with pandas 2.3.3, NumPy and Matplotlib 3.11.2. Keep the notebook in study. It writes Warnings.png. The checksums describe the supplied files before edits. The script book.py also uses nbformat, nbclient and a python3 kernel. Rebuilding the interactive viewer requires Pillow and the compact evidence. The breakdown script uses exclusive creation, so use a separate working copy without the two derived breakdown CSVs.

## Where the numbers come from

* outputs/fields.csv has one row per detector and field or variant. outputs/external-fields.csv covers the 13 Sm-BFO windows. In both, n is the workload for contraction and k is the workload for missing endpoints. The fields contract, absolute, weighted and exclusive count hits, with no credit for unsupported checks. P and Q use different outcomes.
* The two summary tables aggregate counts. The metrics JSON files calculate the corresponding rates and margins. Only the Wei and synthetic cohorts use group resampling. The stress and sensitivity CSVs cover calibration, omission tests and other subsets. breakdown.csv and breakdown-fields.csv assign mutually exclusive outcomes in a separate post-score audit. That audit rebuilt the reference adjacency and checked the signed-error identity against the saved hit totals.
* Lock.json records the 30 frozen files, evidence identifiers and time. Its SHA-256 is e8060acd9b15aa4285a20c32a37c6aebe0d6c39899e3096ea2de621f77551fcb. The two prediction seals precede their corresponding scores. These are local records, without independent time certification. Archive.json covers the later study files, including figures, logs and the notebook. Provenance/Compact-inputs.json lists the separate replay inputs.
* Before freezing the protocol, a duplicate-coordinate example exposed a self-edge in a fast neighbour search. The revised implementation uses an explicit search in that case. The regression test is retained. The first attempt to generate the post-score viewer imported an older module with the same filename. The viewer now loads the local scoring module explicitly. Neither repair used these comparison results to tune a method.

## Source credit and scope

* [Bashir Kazimi and contributors, challenge starter](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3). The organizer scorer and starter detector supply the reference implementation. The MIT notice is in evidence/Learned/LICENSE-starter.
* [H. Eliasson, ParticleLocSeg data and model weights](https://zenodo.org/records/10887716), [paper](https://doi.org/10.1038/s41524-024-01360-0) and [architecture](https://github.com/benke97/ParticleLocSeg/blob/09d3bf9aaec550b55c1cc03c305ad65aea949fae/models.py). The study uses existing localization weights, experimental data, derived coordinates and synthetic noise variants. Provenance/Checkpoint.json records the earlier weight and architecture check. The original weights are omitted. Pretraining overlap has not been ruled out.
* [Wei, Blaiszik, Morgan and Voyles, Benchmark Dataset for Locating Atoms in STEM images](https://doi.org/10.18126/E73H-3W6N). The audited copy contains 233,921,879 bytes. SHA-256 is 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f. The catalogue mismatch remains. The organizer's copy matched, without author confirmation. Retain raw 0144 and exclude raw 0145–0154. The separate displayed variants belong to one scene. The 94-field subset also omits 0131–0140 under the earlier protocol. For display we rescaled, filtered, cropped and annotated the images. Line profiles use linear interpolation and a shared range within each pair.
* [Ghosh et al., Sm-BFO library](https://doi.org/10.5281/zenodo.4555979) and [related work](https://www.nature.com/articles/s41524-020-00396-2). Provenance/Sm-BFO.csv lists 28 files with publisher MD5 values and SHA-256 hashes. The study crops the HAADF images, extracts and deduplicates fitted coordinates, adjusts the origin and adds detector readouts. Registration results are in outputs/external/registration.json. The labels derive from the same material.
* See the source records and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for attribution and reuse terms. Literature leads are recorded in [Sources.md](Sources.md) and Literature-index.json. Sources.md reflects the evidence available before scoring. Its reference to Datta.txt describes a private review copy. Use the linked [preprint](https://doi.org/10.21203/rs.3.rs-11485423/v1) for the related work on spacing errors.

## Who did what

Codex recorded an independent design, implemented both tests, ran the calculations and checked the output. Claude Fable 5.2 proposed a separate design, then reviewed the combined plan. Both calls requested extra-high effort (xhigh) and returned the requested model. The service did not report the effort setting. Both reviewers had the same core brief and evidence inventory, with an added external index for the second review. Claude read a subset and could not open base.py. Its receipts identify the reads. Codex checked the affected file mapping, grouping and fixtures locally. Claude did not independently reproduce the numerical results.

The earlier detector study ran before the scheduled coding launch. The new comparison ran afterwards. The two studies retain their own dates. Nothing here resolves prize eligibility. No submission was sent or changed.
