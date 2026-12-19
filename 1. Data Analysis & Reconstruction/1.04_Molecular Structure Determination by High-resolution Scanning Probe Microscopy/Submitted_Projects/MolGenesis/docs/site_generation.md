# Training data for side-group identification

## Motivation

The supplied ResolveFusion results are synthetic. They show two distinct tasks with different samples. Multi-height whole-molecule ranking got 91.7% on 12 COOH stacks. The known-pose pentacene site test got 0 of 24 COOH trials, split evenly between OH and ethyl. Ethyl scored 9/24 with 12 NH2 predictions. NH2 scored 12/24 with 12 OH predictions. OH improved to 18/24 with three heights. H and methyl were already at 24/24. Adding heights alone did not resolve the three weakest site classes.

For that reason, a panel fixes the scaffold, position, other substituents, nominal orientation, scan settings and height grid while varying the target group. The molecule is reoptimized for each substitution. The local image can change due to both the group and the relaxed scaffold. The H reference defines a geometric frame shared by the panel. It is never subtracted from the true H example. Noise draws are independent. The underlying data include individual scans, paired tip changes, verified rotamers, full tilt triplets and complex edges. See [the archive guide](site_batch.md).

## Suggested use

1. Start with balanced baseline panels and the six evaluated classes. Treat OCH3 and CHO as explicit additional classes for the eight-way evaluation. Use site_group for the target. A whole molecule can have other functional groups and multiple valid target sites.
2. Train a local head on signed, aligned multi-height patches and condition on the known scan parameters when available. Start with the closest layer, then layers 0, 5 and 10 (6.8, 7.3 and 7.8 Å), then all 16. Preserve absolute Hz and the relative variation across heights. Fit any intensity calibration on training data only.
3. Draw matched pairs from matched_pairs.csv within the training split. For COOH include both OH and ethyl as hard alternatives. Include ethyl vs NH2 and NH2 vs OH. Mix crowded and isolated sites. Keep the prior balanced when adding nuisance controls. Reuse the same spatial transform across all heights, masks and site annotations.
4. Evaluate base, tip and rotamer subsets separately. Report confusion counts, per-class recall, tilt, spectator count and scaffold. Many related observations share a core, graph or optimized conformer. Treating every stack as statistically independent will understate uncertainty.
5. The common frame assumes a known position and orientation. For blind prediction, propose attachment sites from a predicted skeleton first. Never pass SDFs, label strings, exact group coordinates, filename order, pair identity or an H image that identifies the answer as model features.

## Generate and audit locally

Run from the repository root in the molgenesis Conda environment. The site tools require psutil and the optional baseline uses scikit-learn.

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/run_site_batches.py --start 4 --count 1 --workers 4 --omp-threads 4 --overlap
python scripts/index_site_batches.py
python -m pytest -q
```

The default output is data/MolGenesis_site_run. A different working directory can be selected with --output for generation and --root for indexing and evaluation. Use a single generator per output directory. Multiple workers have separate native PPAFM state. Tip variants share the combined force field but use independent relaxation scans. A single archive contains 100 samples. Already completed archives are skipped. The .staging directory stores incomplete work. Existing designs.json records the actual cases chosen after preflight. Resume with the same arguments. A STOP file in the output directory drains the queue at a batch boundary. Remove the file before resuming. Use --until with an ISO timestamp including its UTC offset for timed runs. Leave space for staging and the configured disk reserve.

With --overlap, the same process pool can start the next batch during compression. A stop request lets both active batches finish. The generator writes a SHA-256 checksum, compressed ZIP and a small index directory per verified batch. Batch 004 is also retained unpacked by default. Each archive is checked for geometry, coverage, connectivity, targets, scan metadata, finite float32 values, layer diversity, repeated raw data and ZIP integrity. The separate indexer reads the archives back and verifies the checksums, tilt triplets, scan settings, signal hashes and IDs. It produces the following files.

- batches.csv lists archive sizes, timings, checksums and splits.
- catalog.csv joins manifests, site frames and quality checks. prior_batches flags canonical SMILES present in the local pilot or batches 001–003. Exclude any rows with a nonempty duplicate_of before training.
- registration_stress marks the entire panel if any target carbon moved more than two pixels (0.36 Å) from the panel's H reference during relaxation. The default probe keeps these panels separate from training and scoring. They remain valid full scans for robustness tests involving flexible cores.
- matched_pairs.csv gives four difficult pairings per panel and direct RMS differences in Hz. These are descriptive contrasts, independent of model predictions.
- swap_pairs.csv indexes equal-formula positional isomers on a common scaffold and pose. The two samples exchange the target and a second group. NH2 vs OH is included in each targeted batch. The remote pair rotates between COOH vs OH, COOH vs ethyl, and ethyl vs NH2.
- depth_pairs.csv identifies matched scans of the same molecule at −6° and +6°, ordered by the observed height of the target carbon. Starting at 142, selected training batches favor outer sites with at least 0.25 Å contrast in the H reference. The actual change varies with the substituent and the upper LJ envelope. Compare paired predictions to diagnose loss of visibility. Use ground-truth z only for sampling and reporting.
- index/MolGenesis_complex_NNN/patches.npz stores sample_id, clean_hz, noisy_hz and valid. Patch shape is (100, 16, 28, 28). The arrays are derived bilinear samples in Hz at 0.18 Å spacing. Columns point outwards from the target carbon, rows point left of that direction, and the patch center is 1.35 Å outward. The valid mask marks measured pixels. Out-of-frame values use zero padding. Original scans are always in the ZIP.

For the transfer benchmark the training split excludes pyrene and fluoranthene (validation) and pentacene, diazapyrene and quinacridone (test). All TOAT, H2Pc and PTCDA scans and derivatives are a separate challenge split, starting at batch 098. These splits apply to all batches and variants. In other experiments, use canonical SMILES to group by molecule across older and newer archives. Independent train/validation splits per ZIP can leak molecules.

```powershell
python scripts/evaluate_site_patches.py --split all
python scripts/plot_site_panel.py --batch 4 --panel 0
python scripts/site_report.py
```

Run evaluation after the index contains training and held-out cores. The fixed baseline is an ExtraTrees classifier on 7 × 7 spatially pooled noisy patches. It uses no molecular labels as features. It compares single, three and all heights, then adds training controls and expands to eight classes. The test scripts score separate conditions and save per-site predictions and confusion matrices. This baseline measures information in simulated patches under known registration. It does not evaluate ResolveFusion or establish experimental performance.

Use --split val for development. The all option fits each model once and scores all available held-out splits. Subsets called recessed, middle and high use the attachment carbon height relative to the LJ reference. Recessed means below −0.80 Å and high means at or above −0.35 Å. These bins are diagnostic. Accuracy by height can reflect different class frequencies. The report writes an offline index.html and a short README.md. Report links are relative, so keep each ZIP and its matching index directory together.
