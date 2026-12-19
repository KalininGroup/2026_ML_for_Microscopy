# Know when to stop: dwell is the wrong knob

Submission for **Microscopy Hackathon 3, challenge 3.19**. Measures eutectic-carbide area fraction in high-chromium cast iron from SEM images and decides whether to accept, request another view (more dwell or a higher voltage), or abstain.

**Read `REPORT.md` first.** It covers the question, method, results, physics, negative results and limits.

## Headline results

- **Official 10 kV replay** (12 regions, specimen held out; the starter's best is 14.26 pp, everything accepted). The cheap image with the bracket-corrected estimator gives 4.76 pp, with 8 of 12 regions within 5 pp. Adding the selective-reporting gate brings wrong stops down from 4 of 12 accepted to 1 of 7, with 2.49 pp error on accepted regions, at 1x cost.
- **Expanded benchmark** (specimen and instrument held out). Starting at 20 kV and gating one cheap image gives 19 correct, 1 wrong stop and 14 withheld out of 34. Accepting everything gives 26 correct and 8 wrong. The whole benefit comes from withholding the as-cast specimen.
- **Physics.** In paired comparisons on the same region and instrument, going from 5 to 20 kV improves error by a median of 15.7 pp, while extra dwell changes it by less than 1 pp.

All counts are in `results/final_tables.csv`. Read `REPORT.md` for the limits, which matter here.

![Four outcomes for five policies](figures/fig5_four_outcomes.png)

## Layout

```text
REPORT.md          full write-up
docs/              project_summary.pdf (2-page submission summary), build_summary.py, VIDEO_SCRIPT.md, SPEAKER_NOTES.md
LICENSE            MIT
requirements.txt   Python packages used by src/
FROZEN.md          code fingerprints and fitted models recorded before the lockbox was opened
official/          starter-format results: round 1 (roi_results.csv, summary.json) and round 2 (*_round2.*)
results/           per-acquisition features and decisions (development, starter, lockbox)
figures/           figures 1-6 (2 and 3 are round 1, superseded) and two qualitative examples
src/               runnable pipeline (relative paths; run from inside src/)
frozen/            byte-identical frozen policy files + verify_hashes.py
exploration/       day 1-2 scripts kept as a record of what was tried (absolute paths, not maintained)
```

`src/` files are the frozen files with absolute paths replaced by relative ones; the logic is unchanged. Running them from a clean copy reproduces every reported number, including feature extraction from the raw images.

## Reproduce

Python 3.10+. From the folder that contains this README:

```bash
git clone https://github.com/DL4EM/michack3-reliable-sem.git
(cd michack3-reliable-sem && pip install -r requirements.txt)
pip install -r requirements.txt
(cd michack3-reliable-sem && python scripts/download_data.py)     # starter 10 kV subset (~290 MiB)

cd src
python fetch_extra.py            # other instruments and voltages, BSE only (~1.6 GB, resumable)
python prepare_extra.py dev
python prepare_extra.py lockbox
python multi.py starter && python multi.py dev && python multi.py lockbox   # features (~3 min on CPU)
python devan.py                  # per-instrument analysis
python policy_v2.py              # development results
python lockbox_eval.py           # locked-microscope results
mkdir -p official figs && python official.py && python figs.py
python ../frozen/verify_hashes.py

# round 2 (current method)
python feats_v3.py starter && python feats_v3.py dev && python feats_v3.py lockbox
python audit.py && python budget.py          # four-outcome audit, error budget, separability
python labelfree.py && python ctrl_eval.py && python robust.py
python ctrl_official.py && python official_v2.py && python figs2.py

# round 3 (tested, not adopted): second-detector rescue
python fetch_det.py 540   # repeat until nothing remains (~1.4 GB)
python det_feats.py && python det_eval.py

# audit response: gate variants, denominators, paired effects, separability robustness, final tables
python gates.py && python audit2.py && python audit3.py && python final_tables.py && python fig6.py
```

`fetch_extra.py` takes an optional time budget in seconds and resumes where it stopped. Re-run it until it reports nothing remaining.

## Timeline and disclosure

The challenges were released on the Miro board on December 14, and work on this one began that evening, a few hours before the opening session on December 15. The round-1 method was frozen then (see `FROZEN.md`). The audits, final tables, figures, report and summary were completed during the hackathon. Claude (Anthropic) and ChatGPT (OpenAI) were used as AI assistants for coding and writing. External code and data are credited under Data and licences.

## Data and licences

The data come from the HCCI dataset by Bachmann, Stiefel and Müller (supervised by Mücklich), Zenodo 10.5281/zenodo.21931379, CC BY 4.0. Please cite it. The starter code is © its authors under MIT. Code in this folder by Alif Jawad, MIT licence (see LICENSE). The dataset is not redistributed here; the scripts download it from Zenodo.
