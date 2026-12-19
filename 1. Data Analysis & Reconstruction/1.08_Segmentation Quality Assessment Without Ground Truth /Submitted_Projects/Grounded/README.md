<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="shared/app/mask_inbox/web/logo-dark.svg">
    <img src="shared/app/mask_inbox/web/logo.svg" alt="Grounded" width="280">
  </picture>
</h1>

You have microscopy images and segmentation masks from models, with no ground truth. Grounded ranks the candidate masks for each image, highlights likely error regions, and routes each image as accepted, rejected, or needing human review.

![One image in Grounded. Red areas mark where the top-ranked mask disagrees with the other two masks. The side panel shows its score, the ranking of all three masks, and three places to inspect.](shared/app/mask_inbox/docs/result.webp)

*A thin frozen cell slice, called a lamella, milled for cryo-electron tomography. Red areas mark where the other two masks disagree with the top-ranked mask.*

This is our entry for challenge 1.8 of the Machine Learning for Microscopy Hackathon 3, "Segmentation quality assessment without ground truth". Watch the video at https://www.youtube.com/watch?v=qPiZsD8Tyc8 and read the two-page summary at https://drive.google.com/drive/folders/16wQhCWcLGzXOBj0T_FpxcrRwqZooLdZW.

## Try it

Try Grounded in your browser with nothing to install at https://try-grounded.vercel.app.

To run it locally, [install uv](https://docs.astral.sh/uv/getting-started/installation/), open a new terminal, and run this command. It opens 24 sample images with a guided tour.

```sh
uvx --from "https://github.com/will700/mic-hackathon/archive/refs/heads/submission.zip#subdirectory=shared/app" grounded demo
```

Press Ctrl-C to stop the server. Your images stay on your computer.

## Run it on the challenge data

```sh
uv tool install "https://github.com/will700/mic-hackathon/archive/refs/heads/submission.zip#subdirectory=shared/app"
grounded run FOLDER --ranking
```

If your terminal does not find `grounded`, run `uv tool update-shell` and open a new terminal.

| Dataset | Expected layout in `FOLDER` | Runtime per image on a laptop |
|---|---|---|
| Lamella | `data.csv` with columns `image_id`, `image`, and `label_A` through `label_D`, plus the files it lists | 0.5 seconds |
| Vesicles | `image` and `segmentations` folders, as in `CryoET_Synaptic_Vesicle` | 6 seconds |
| Placenta | `image` and `segmentations` folders, as in `Hackathon` | 1 minute, 5 GB RAM |

Outputs written to `FOLDER/results`:

- `ranking.csv` has a single column, `file`. The masks for each image appear consecutively with the best mask in the top row. For a lamella image, the first of its four rows is our pick for the proofread mask.
- `picks.csv` has one row per image with the top-ranked mask, the full ranking, and any file error. `pred_C` refers to the mask in column `label_C`.

Important details when running on new folders:

- **No ground truth is needed.** `key.csv` can be absent, and `grounded` never opens it if it is present.
- **Bad files do not halt a run.** `grounded` skips damaged or missing files, ranks the remaining images, and lists any skipped files at the end.
- **Use the ranking, not the score.** `scores.csv` records how closely a mask agrees with other masks, so a proofread mask can receive a lower score than a model mask while still ranking first.
- **Custom volume names require `--object`.** If new volumes do not start with `CryoET` or `WL`, pass `--object vesicle` or `--object placenta`.

Run `grounded FOLDER` to inspect the same results in your browser.

## The four challenge deliverables

| Deliverable | Where to find it |
|---|---|
| Quality score without ground truth | Per-image score, routing verdict, and reasons in the web interface, `results/decisions.csv`, and `results/scores.csv` |
| Full mask ranking | For 3D datasets, see [vesicle_ranking.csv](submission/vesicle_ranking.csv), [placenta_ranking.csv](submission/placenta_ranking.csv), and [the format notes](submission/README.md). For lamella, run the command above. |
| Error maps | Red regions in the web interface. Pass `--error-maps best` to save them as files. |
| Expert review triage | The lowest-confidence image opens first, focused on the regions where masks disagree most. See [how checking works](shared/app/mask_inbox/docs/checking-images.md). |

## Results

| Evaluation | Result |
|---|---|
| Lamella, picking the proofread mask among four | 25 of 37 held-out images, or 68%. Random chance is 25%. Counting each milling series once gives 65%, with a 95% interval of 43% to 85%. |
| Lamella, auto-accepting on three model masks in Balanced mode | 26 of 37 images accepted, with 1 bad mask exceeding 0.4% pixel error. |
| Vesicles, rank correlation over 8 masks | 0.98 mean across 5 labelled volumes, ranging from 0.95 to 1.00, where 1 is perfect and 0 is chance. |
| Placenta, rank correlation over 10 masks | 0.96 mean across 2 labelled volumes, scoring 0.95 and 0.96. |
| Retraining after correcting 10 images | Pixel error drops from 5.5% to 3.1% when our checks select the 10 images, compared to 3.8% for 10 random images. |

Known limits:

- **Auto-accept thresholds do not transfer to unseen models.** On masks from models we trained ourselves, roughly half of accepted lamella masks and a fifth of accepted vesicle masks were bad. We measured this with the previous judge version, which uses the same thresholds.
- **Sample sizes are small.** We held out 37 lamella images while setting thresholds, and only 7 volumes have published ground truth.
- **Reliable ranking requires at least three masks.** With one or two masks, `grounded` routes every image to human review. Lamella masks still receive an order, while volume masks do not.
- **Shared model errors go undetected.** If all candidate masks make the same mistake, `grounded` cannot spot it.

Read [the full evidence table, reproduction scripts, and caveats](evidence/README.md). You can reproduce the first four results locally.

## How it works

Judge v7 evaluates each candidate mask with three checks. It compares candidate masks to rank them and never outputs a merged mask.

1. **Image fit.** It estimates how each material looks where all masks agree, then scores each mask on the pixels where masks disagree. This picks the top lamella mask and weights each placenta mask.
2. **Physical validity.** A lamella is a single slab, so any mask that splits the lamella into disconnected pieces ranks behind intact masks. Volumes do not use this check.
3. **Mask agreement.** Pairwise and leave-one-out overlap orders vesicles and placenta and sets the auto-accept decision.

Judge v7 uses no neural networks and requires no training. We calibrated lamella thresholds on the proofread masks of 132 development images, and we calibrated volume thresholds on how closely the provided masks agree.

## Repository layout

| Path | Contents |
|---|---|
| [`submission`](submission/README.md) | The two 3D ranking CSV files |
| [`evidence`](evidence/README.md) | Reproduction scripts, saved outputs, and caveats for every number above |
| [`shared/app`](shared/app/README.md) | The `grounded` tool, its test suite, and [`judge/v7`](shared/app/mask_inbox/judge/v7) |
| [`docs`](shared/app/mask_inbox/docs/README.md) | User guides, lab integration docs, custom judge instructions, and [known limits](shared/app/mask_inbox/docs/what-it-cannot-do.md) |
| [`docs/methods-reviewed.md`](docs/methods-reviewed.md) | The 40 published methods we reviewed before our experiments, with the paper for each and how well it fits each dataset |
| [`docs/bibliography.bib`](docs/bibliography.bib) | BibTeX bibliography of key papers checked and exported with Valency MCP |

All three days of experiments, notes, and decisions live on the [`main`](https://github.com/will700/mic-hackathon/tree/main) branch. Browse the datasets and logged experiments in [the explorer](https://seg-explorer.vercel.app).

## Credits

- **Datasets.** Lamella data is by Casper Berger and Michele Darrow on [Zenodo 24786597](https://doi.org/10.5281/zenodo.24786597), licensed CC BY 4.0, with downsampled images bundled in the demo. Vesicle data is by Calina Glynn and colleagues on [Zenodo 24830753](https://doi.org/10.5281/zenodo.24830753), licensed CC0. Placenta data is by Dolapo Adebo and colleagues on [Zenodo 24831145](https://doi.org/10.5281/zenodo.24831145), licensed CC0.
- **Dependencies and methods.** Built with NumPy, SciPy, scikit-image, Pillow, tifffile, imagecodecs, and mrcfile, using the [Inter](https://rsms.me/inter/) font under the SIL Open Font License and [Rune Icons](https://runeicons.com) under Apache 2.0. Vesicle voting implements STAPLE by [Warfield and colleagues, 2004](https://doi.org/10.1109/TMI.2004.828354).
- **Literature workflow.** We used Valency MCP to search, verify, and export citations ([docs/bibliography.bib](docs/bibliography.bib)), surfacing Zenk et al. (2025) on pairwise agreement and risk-coverage and confirming primary sources for STAPLE and conformal risk control.
- **AI disclosure.** We used AI coding agents to write most of the code and run many of the experiments.
- **Team.** Yoel Gal, Fred Levy, Giorgia Riley, and Will Talbott. Fred Levy designed the logo.
- **Licence.** Released under the [MIT licence](LICENSE).
