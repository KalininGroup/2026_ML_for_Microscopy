# CryoTrust algorithm integration

Discovery in Focus · Challenge 1.8 · Dataset 3

The viewer ranks four existing masks per SEM image. The original A–D labels stay fixed when scores change. Use this workflow to compare blind rankings, check the image evidence and send a reproducible result to the evaluation team.

## 1. Start from a common run

To use the extracted TIFFs directly, run `python3 demo.py --template outputs/team-v1`. This prepares the complete pair and writes the template. For the commands below you can replace `.venv/bin/python app.py --run outputs/viewer-run` with `python3 demo.py` to keep using this prepared run. A bundle requires the exact same base run ID.

For the archive workflow, follow [viewer setup](VIEWER.md) to install dependencies. Place the matching extracted TIFFs and `data.csv` in `dataset3/`. Use the two unmodified files from one execution of [quality.py](quality.py) in `outputs/viewer-run/`. To generate them yourself, run the first command with the folder containing the original `data.zip` and `data.csv`. Skip it if you already have the pair.

```sh
.venv/bin/python quality.py /path/to/archive-directory outputs/viewer-run
.venv/bin/python app.py --run outputs/viewer-run --validate
.venv/bin/python app.py --run outputs/viewer-run --template outputs/team-v1
```

The template contains `methods.json` and two blank CSVs. Each CSV already has the 676 keys for this release. Send a copy to each contributor. A filled method can run by itself. Delete unused entries from the JSON list before validating. Keep each contributor's original files separately.

| Contributor | Deliverable | How the viewer uses it |
| --- | --- | --- |
| Ranking | One numerical score per mask with a direction and version | Sorts four candidates and computes the review queue |
| Computer vision or morphology | One numerical measurement per mask per CSV, with units when known | Shows evidence by original mask and includes it in exports |
| Integration | One descriptor per signal in a shared bundle | Checks identifiers, joins rows and compares methods |
| Research and evaluation | Frozen results, assumptions and method versions | Evaluate independently after locking the blind run |

## Optional research rankings

Generate a bundle once from the extracted TIFFs and an unmodified base run. Use a new directory for each generation. Start the viewer with the same base run and select **Boundary Blend** or **Chelsea 50/40/10** in the method menu. The default remains Combined score.

```sh
python3 demo.py --research-bundle outputs/chelsea-v1
python3 demo.py --bundle outputs/chelsea-v1
```

For an existing saved run, add `--run outputs/viewer-run` to both commands. To freeze all eight methods, add `--verify-images --freeze outputs/research-snapshot-v1` to the second command. Start without `--bundle` for the six-method baseline. Each bundle is tied to its base run and gets a separate browser review ID.

[Research scoring](research_ranking.py) adapts [Chelsea Zhao’s Dataset 3 study](https://github.com/rulangyuezhao-cmd/microscopy-hackathon-3-1.8/tree/19c85b6/experiments/visible_damage). The generator verifies the saved evidence against native TIFFs and writes a schema-1 descriptor and two full-precision CSVs. The version combines the study revision with a hash of the local scoring script. Only the offline evaluator needs the answer key.

- **Boundary Blend** averages outer contrast with the mean adjacent intensity change across horizontal and vertical lamella transitions. Each side must retain its class three pixels farther out. With no valid transitions, the mask uses outer contrast alone.
- **Chelsea 50/40/10** weights boundary blend at 50%, negative vacuum intensity SD at 40% and peer Dice at 10%. Vacuum uses class 4 and the same whole-frame percentile normalization as the viewer. Missing vacuum pixels stop generation and identify the affected image and slot.
- Each component is centered across A–D and divided by its range. A constant component contributes zero. Signed values are relative to the four masks in one frame. Small measurement differences can stretch across the whole scale. Review 16-bit cases manually.

New snapshots record `reference-v1`. Both research methods, Combined and Boundary contrast use an absolute tolerance of `1e-12` for leaders and offline reference rank bounds. A near-tie for second and third can change guaranteed top two without affecting the winner. Other methods use exact equality. For the eight-method release, reproduce the retrospective split and six fixed rules by adding `--grouped` to the research freeze command. This verifies all 169 cases from the TIFFs and requires the full dataset.

### Inspect a disagreement

With both research methods loaded, open **Methods → Review 16-bit disagreements**. This selects all 16-bit images, compares Boundary Blend with Chelsea 50/40/10, and shows cases with different unique leaders. The totals still describe the entire selection. Use the outcome menu to include ties or agreements. The viewer has no split or answer key. For the validation subset use the offline evaluation workflow.

Choose **Inspect** to open a case. Under **What separates the masks?**, the first mask follows Chelsea’s display order. The comparison starts with the displaced Boundary Blend leader when there is one, otherwise the second displayed mask. Choose a different comparison mask to explore alternatives.

- The signed bars show the first mask minus the comparison mask, with a common scale from −0.50 to +0.50. Their unrounded sum equals the difference in the centered scores. Negative terms favor the comparison mask.
- Vacuum SD is measured after whole-image intensity normalization, before scaling across masks. A small difference can contribute strongly after scaling. Check the SEM in **Compare** with differences highlighted. The review decision stays yours.
- The breakdown stays hidden if the four reconstructed scores disagree with the loaded method by more than 1e-12 or a required input is missing. The case report records the displayed breakdown. Independent review stays separate.

The comparison table shows each raw gap and a bar for its share of the method’s score range on that image. The CSV adds `reference_relative_gap` and `compared_relative_gap`. A range within the method’s tie tolerance yields zero. Cases without lamella have no relative gap. Use the tie flag when printed scores look identical.

## 2. Describe the contributions

Use the generated `base_run_id`. This example matches the original saved run for Dataset 3. Change the display names, IDs and versions to describe the actual measurements.

```json
{
  "schema": 1,
  "base_run_id": "04d798886a08",
  "signals": [
    {
      "id": "team_score", "kind": "method", "name": "Team score",
      "file": "scores.csv", "version": "v1", "direction": "higher"
    },
    {
      "id": "boundary", "kind": "feature", "name": "Boundary measurement",
      "file": "boundary.csv", "version": "v1", "unit": "px"
    }
  ]
}
```

- Put each CSV next to `methods.json`. Use unique IDs starting with a lowercase letter, followed by lowercase letters, digits or underscores, up to 40 characters. Built-in IDs and evidence names are reserved. Each entry may include a short `description`.
- Each CSV needs exactly `image_id,label,value`. Match the manifest ID and original uppercase letter. Supply one finite number for every pair in any row order. Blank, duplicate, unknown or missing values fail validation. Keep answer keys, annotations and origin metadata outside the bundle.
- A **method** requires `direction` set to `higher` or `lower`. Signed scores are valid. An optional `rank` column must assign positions 1–4 once each per image, consistent with that direction. Equal values may use either order. All equal best scores remain tied. Without ranks the viewer uses alphabetical order for display within ties.
- A **feature** may include a `unit`. It appears in the evidence panel as supplied. No weight is inferred. To test a combination, compute the combined score separately and add it as its own method.
- Optional method field `priority` names a second CSV with `image_id,gap,mean_disagreement,no_lamella_in_any`. The viewer checks that it reproduces the derived queue. Use `True` or `False` for the flag and the original image disagreement in [0, 0.75]. Cases missing lamella in all masks come first, then smaller absolute top-two gaps, higher mean disagreement and image ID. Omit this file to let the viewer generate it.

## 3. Validate and inspect

```sh
.venv/bin/python app.py --run outputs/viewer-run --bundle outputs/team-v1 --validate
.venv/bin/python app.py --run outputs/viewer-run --bundle outputs/team-v1
```

Open [the local viewer](http://127.0.0.1:8765/). Choose **Methods** and compare the new method against Combined score. Inspect changed leaders and shared first places separately. Repeat on 16-bit images and individual batches. **Export comparison** saves the visible case subset. **Download run manifest** records the entire experiment. Restart the server after changing files.

A small score gap is a review cue. It has the method’s own units. Imported bar lengths show the range within the current image, with the best value at full width. The exact numeric value and direction determine the ranking. Never infer scientific accuracy from agreement, a small gap or a four-mask vote.

## 4. Freeze for evaluation

Omit `--bundle outputs/team-v1` for the six starter methods alone. Use a new destination for every snapshot.

```sh
.venv/bin/python app.py --run outputs/viewer-run --bundle outputs/team-v1 \
  --verify-images --freeze outputs/snapshot-v1
```

The default validation checks tables. Image verification additionally decodes every SEM and mask, checks dimensions, mask classes, batch, bit depth, per-mask lamella and defect counts and mean pixel disagreement against the saved run. It records a separate `pixels_sha256` for decoded pixel arrays. It does not recompute the submitted methods.

Each method directory has a **ranking.csv** with four rows per image and a **priority.csv** with one row per image. Read `method_score` and `direction` for that method. The `score` column retains the original combined score. `tied_first` flags every shared leader. `tie_atol` records the absolute tolerance from the best score. Additional measurements use `feature_<id>`. Keep these analysis exports separate from the original input pair.

**comparisons.csv** counts equal unique leaders, different unique leaders, ties and cases missing lamella across each ordered method pair. The categories sum to the total case count. **manifest.json** is written last. It contains input and output SHA-256 hashes, method descriptions, source hashes, library versions and case counts. The base ID is sensitive to the exact bytes of the original inputs, including CSV line endings. A changed bundle gets a separate run ID for browser reviews. The experiment ID also tracks source and runtime changes. Compare pixel hashes separately. Preserve the original input pair, bundle and Git revision to reproduce a snapshot. The revision records the checkout HEAD and whether local runtime files have changes. For an archive without Git, these are null and the package records its source revision separately.

To recheck a snapshot, rerun the same command with `--check-snapshot outputs/snapshot-v1` in place of `--freeze outputs/snapshot-v1`. The checker regenerates the expected CSVs in a temporary directory and compares their hashes with the manifest and the files on disk. A snapshot with pixel hashes triggers full pixel verification. Git metadata changes alone are reported separately. Byte-level source, dependency or input changes require a fresh snapshot.

For a mismatch, first confirm that everyone used the same unedited manifest and CSV pair. Regenerate the template against the chosen base and recheck the original image and slot assignments. Avoid editing the base ID just to get past validation.

## Checking Nuh’s ranking exports

Use the original blind `quality.py` tables for `--run`. Keep the handoff in a separate folder. These commands assume a prepared local run at `outputs/viewer-run` and the formats from `nuh/ranking` commit `ce22225`.

```sh
python app.py --run outputs/viewer-run --check-handoff handoff/img_0015
python app.py --run outputs/viewer-run --ranking-runs run01_combined run01_contrast --validate
```

The first command checks a single image with eight ranking rows and two priority rows. The second expects both complete folders, each with `ranking.csv` and `priority.csv`. For Dataset 3 each folder contains 676 candidate rows and 169 queue rows. A shorter sample cannot validate a full run.

The adapter maps `combined` to `score` and `contrast` to `contrast`. It checks each image and candidate against the local evidence, scores, tie flags and ranks, then checks the ordered review queue. The active value is `method_score`. The original `score` always represents Combined. A tied queue's `top_label` is only the first displayed slot.

Omit `--validate` to view the checked results, or use `--freeze` with an unused destination. The viewer keeps six built-in methods. The manifest records four additional SHA-256 hashes when both exports are supplied. Repeat the same input flags when checking a snapshot. This verifies table agreement. Identical source images require independent input provenance.

For Nuh’s run01, the importer allows a difference of up to four units in the last place (`4 * math.ulp(local_value)`) in the auxiliary `edge` and `starter` columns only. This accommodates small differences between platforms. Scores, ranks, tie flags, gaps, review order and every other field still have to match exactly. The viewer retains its local measurements and fingerprints the original CSV bytes. Recheck the source data and scoring environment if a difference exceeds this limit.

### Interpreting the results

Combined and Boundary contrast share first place within an absolute distance of `1e-12` from the best score. The gap and queue ordering use the original full-precision values. Use `tied_first` to identify co-leaders even when the gap is positive. The viewer preserves ordinal display positions and A–D labels. Offline evaluation applies the declared tolerance at every reference position.

The manifest's `candidate_groups` compares the two methods for images where any candidate has class 3 pixels and for images where none do. These groups describe the four candidate masks. They cannot establish whether the specimen contains a defect. Keep the reference key and external annotations out of the blind run.
