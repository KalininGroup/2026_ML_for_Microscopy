# Same Sites | Which spacings survive smoothing?

Challenge 1.18, Can we trust the atoms? 15 December 2026, Erlangen. Private experiment supplement. Neither submission archive was replaced.

## What to open

* Open **Open.html** in a browser. It works offline. On 0021 switch from U-Net to the starter. On 0022 the U-Net passes the image test but loses 23 pairs. The crop highlights changed pairs. Both examples were selected after scoring. All 114 experimental and stress views are available. Reference overlays require labels.
* **Learned.ipynb** is an executed analysis of saved scores. Run it from this directory with Jupyter, NumPy, pandas and Matplotlib. No GPU or source downloads are needed for that analysis. The notebook checks the frozen code and primary results. Keep line endings intact.
* **Protocol.md** records the comparison, baseline, stop rules and uncertainty method. Its final amendments control. **review/** contains both designs, both critiques and model receipts. **lock.json** covers the protocol, scoring code, sources index and design records. **results/verification.json** checks the primary outputs.
* Each results directory has measurements, summaries, uncertainty or sensitivity checks where applicable, and image-level scores. In coverage.csv filter by both detector and method. The method named starter on the unet rows applies starter confidence to U-Net results. The starter detector has its own starter confidence rows. Raw and filtered detections are stored in the NPZ files. localization.csv reports mean and median matched distances. The synthetic and Wei strata tables separate noise levels and materials. Read the ten blur views as one series.
* Run `python -I -B check_release.py` from the extracted archive to check SHA-256 digests using the standard library. The manifest checks consistency with this copy. It does not certify publication or priority.

## Decision

Use the original input as a first pass for this localization U-Net on these fields. Check both versions before choosing an individual spacing. On Wei, Gaussian smoothing increased matched sites and available spacings, yet unmatched predictions grew enough to reduce pooled F1 from 0.675 to 0.545. Giving each field equal weight reduced the mean F1 by 0.010. The five largest increases in unmatched detections account for 54.8% of the net increase. That concentration analysis was exploratory.

The learned warning showed no advantage. We needed at least three additional usable fields at 71 accepted, with other safeguards in the protocol. The geometry and agreement controls already selected every one of the 36 usable fields. Only 64 of 1,152 development frames had nonzero loss. The 200-event requirement failed. On 75 Wei fields with at least one measurable input pair, the exploratory regressor predicted mean loss of 2.4% against 12.5% observed. It should not certify measurements. The site model had only 44 positive examples and was never trained. Fixed queues estimate what ideal review could cover. We performed no human or hardware validation.

The challenge uses F1 of at least 0.80. Our additional rule also requires at least one measurable input pair and loss below 10%. A pair is a reference nearest-neighbour spacing, with both endpoints matched within 2 pixels. Missing a site relative to imperfect labels does not prove a physical change. Predictions were sealed before evaluation scoring. These cohorts already had starter results. Repeated-label groups are proxies for dependence. We cannot establish new-specimen generalization or independently audit the pretrained model's training membership.

## Full reconstruction

Use independent directories for inputs and each new run. These instructions match the Windows setup used here. The exact GPU build and package versions appear in Checkpoint.json. Use Python 3.12 with assertions enabled. Use a short local path, allow several GB of RAM for import and enough space for the prepared images.

1. Put these files under a local directory such as `C:\MLM\inputs`. The archive contains no weights or source archives.
   * [H. Eliasson, Model Weights and Data](https://zenodo.org/records/10887716) supplies `experimental_test_set.pkl`, `simulated_SSIM_test_set.pkl` and `weights_localization_model.pth`. The separate training archive is unnecessary.
   * Save [the pinned ParticleLocSeg architecture](https://github.com/benke97/ParticleLocSeg/blob/09d3bf9aaec550b55c1cc03c305ad65aea949fae/models.py) at `ParticleLocSeg\models.py` beneath that directory. The importer accepts LF text by restoring the verified checkout's CRLF line endings before checking the hash. The code only accepts the exact pinned bytes after normalization.
   * Save [Wei, Blaiszik, Morgan and Voyles](https://doi.org/10.18126/E73H-3W6N) as `wei_atom.h5`. Require 233,921,879 bytes and SHA-256 `1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f`. This is the challenge team's audited copy. The catalogue differs and no author-certified correction was supplied. Keep /raw/0144. Exclude /raw/0145–0154. Treat /imgs/0145–0154 as a separate one-scene stress test. See Protocol.md for full exclusions.
2. In PowerShell from this extracted folder, set `$prep` to the Python executable for preparation and `$gpu` to the inference executable. Prepare with NumPy 2.2.6, pandas 2.3.3, h5py 3.16.0 and SciPy 1.18.1. Use the inference environment in Checkpoint.json with a compatible NVIDIA driver. The script refuses an existing destination.

```powershell
& $prep -I -B -X utf8 .\reproduce.py C:\MLM\inputs C:\MLM\fresh
& $gpu -I -B -X utf8 C:\MLM\fresh\study\run.py
```

3. Check results/verification.json under the new study. Compare using the command below. Run the optional analyses from this release only after copying their scripts into the freshly built study folder. The original run directory has write-once logs. Never run run.py inside this archive.

```powershell
& $prep -I -B -X utf8 .\compare_replay.py C:\MLM\fresh\study
```

The optional scripts localization.py, sensitivity.py, interaction.py, cpu_audit.py and view.py use the same inference environment. To rebuild the viewer, copy build.py, template.html, intro.txt, coverage.png and findings.html into the fresh study directory. Run view.py then build.py. The release omits the duplicate intermediate frames-view.json. The notebook generates the coverage plot. The CPU check uses the inference environment to load the network, then repeats the 20 experimental readouts on CPU.

## Provenance and disclosure

The [starter](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3) supplies preparation, scoring and the classical detector. See LICENSE-starter. We compared it with the [published localization network](https://doi.org/10.1038/s41524-024-01360-0), held fixed. The image overlays and filtered views are adaptations of the cited data with display rescaling, coordinate overlays and Gaussian filtering. See [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the source records for attribution.

Codex implemented and ran the study. Claude Fable 5.2 independently proposed a design and exchanged critiques with Codex. Both had the same evidence inventory and core brief. Claude inspected a subset, documented in review/. Both calls requested xhigh and returned the requested model. The service did not echo the effort setting. Neither model's opinion counts as experimental validation.

The first dry run stopped on missing mock image dimensions. Only that fixture changed before the final local lock at 15:17:23 CET. The record in history/fixture-only preserves the failure. Local paths are redacted in the distribution copy. The main run finished at 15:23 CET, during the welcome session, before the scheduled 16:00 CET launch. Preserve those dates when disclosing prior work. This is a local freeze, without external preregistration. New summaries, plots and CPU checks were added after scoring. Nothing in this archive establishes prize eligibility or represents an entry submitted to the organizers.

## Replay result

A second run began with the source files, restored the architecture from LF text and verified every input image and label array. The same computer and software ran all model and scoring stages again. Of 123 tracked outputs, 103 had identical bytes, including all predictions, decisions, measurements and analysis tables. Only the timestamps, durations and dependent receipt hashes differed in the remaining 20. Both runs passed identical checks. See Replay.json. This tests computational repeatability on one machine.
