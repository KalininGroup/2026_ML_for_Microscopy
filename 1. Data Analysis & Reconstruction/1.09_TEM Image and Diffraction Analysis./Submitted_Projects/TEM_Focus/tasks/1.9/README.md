# 1.9 · TEM focus and diffraction

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L160-L171) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P1 · medium effort · Preliminary

Estimate defocus and astigmatism from TEM images and identify specimens and lattice parameters from diffraction.

[Baseline](../../tasks/1.9/baseline) · [Solutions](../../tasks/1.9/solutions) · [Results](../../tasks/1.9/results) · [Research](../../tasks/1.9/research) · [Lovro](../../tasks/1.9/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

**Local evidence** · 82.7 → 84.8 combined on 64 locally simulated cases. All 92 organizer cases remain unscored. On the held-out synthetic set s1 (160 cases) Lovro’s combined fitter scores 94.2 against 92.8 for the bias-corrected reference.

Quadratic peak refinement raised diffraction from 81.7 to 85.9 with optics fixed at 83.6. One noise-free gold pattern explains most of the gain. Three of six geometry averages worsened. Lovro reports stronger optics on separate synthetic panels. By dose on s1 the combination gains +1.7 at 50, 0.0 at 200, −0.6 at 1000 e/px and +4.4 noise-free, only through fewer failures. Lovro’s fitter alone scores 92.0, below the corrected reference, so its lead on s0 was partly tuned. The +1.1 nm bias correction carries most of the gain (+4.1). Synthetic replay reduced focus error from 1.242 to 0.267 nm across 144 groups. With at most one corrupted sector the robust baseline won. A separate refit improved 0.293 to 0.221 nm. Independent local replay (synthetic diagnostic). Focus error improved by a factor of 1.063. A fresh charge recovered the missing second-panel control after timeout 855. Independent synthetic check. Spectral fitting reduced error from 0.23492 to 0.20352 nm against refitting. It lost on 61 groups. Independent synthetic check. Decay fitting reduced average error from 0.20650 to 0.20459 nm. The paired interval included zero, and clean focus regressed. Independent synthetic check. Regularized decay averaged 0.224089 nm versus 0.224110 for free decay. The gain interval included zero and both clean conditions worsened. Independent synthetic check. Masking lowered mean error from 0.210175 to 0.201321 nm versus decay. Clean focus and deep errors rose by 0.000453 and 0.000066 nm, failing both checks. Independent synthetic replay. Excision preserved all 36 clean estimates but averaged 0.214799 nm error versus 0.214787 for heldout. The paired interval includes a tie. The recovered development output lacks its runtime pilot digest. Synthetic replay. Partial masking averaged 0.209308 nm error against 0.200752 for heldout and 0.200785 for excision. Both hard masks also won on three contaminated sectors. Synthetic replay. Three-sector error was 0.229220 nm versus 0.229120 for excision and 0.228760 for heldout. All 41 untriggered estimates matched decay. Alternate averaged 0.199105 nm versus 0.197835 for heldout. Both clean depths regressed despite disjoint fitting and test bins.

No independent review in this snapshot.

## Scoring

The scorer combines optics and diffraction. Optics tolerances are 5 nm defocus, 3 nm astigmatism and 10° axis. Diffraction rewards specimen identity and lattice accuracy at 0.02 Å scale.

## Data and access

The 8.6 MB release has 60 optics images and 32 diffraction cases. Organizers retain TRUTH.csv. The local comparison uses 40 optics cases and 24 diffraction patterns with assumed lattice values.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-9) · [Submission checklist](../../SUBMISSION.md)

Given saved local outputs, use python3 repo/challenges/03-analysis-ground-truth/score_analysis.py c3_local/predictions.csv c3_local/truth.csv --by-dose c3_local/cases.csv from temview. The external kit and local truth are required. For the by-dose fitter table run solutions/lovro/compare_fitters.py on the saved fits.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.9 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Target the near-focus and −155 nm alias failures, which limit every fitter more than dose does.
2. Remove each diffraction geometry in turn and check whether the gain depends on gold.
3. Validate all 92 prediction rows and units offline, keeping the organizer score unknown.

## Delivery requirements

Prepare the prediction CSV for both parts and a dose breakdown. Keep synthetic scores separate from the organizer test.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
