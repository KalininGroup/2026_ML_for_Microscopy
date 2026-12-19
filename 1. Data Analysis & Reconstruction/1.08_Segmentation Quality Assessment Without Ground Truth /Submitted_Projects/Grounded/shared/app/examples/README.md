# Running Grounded in a pipeline

Both examples ran from start to end on the sample images, on a Mac, with Snakemake 9.27 and Nextflow 26.10.

These two example pipelines generate masks with three models, run Grounded on them, and pass only accepted masks to downstream analysis. Images that Grounded does not auto-accept wait for human review.

## Try an example

Install [uv](https://docs.astral.sh/uv/), [Grounded](../mask_inbox/docs/quick-start.md), and either Snakemake or Nextflow with Java 17.

```
cd snakemake                          or: cd nextflow
grounded sample sample               20 images, and the masks the first step takes
mkdir cases && cp -R sample/images cases/images

snakemake --cores 4                   or: nextflow run main.nf -resume
```

`table.csv` records one row for each accepted image. Review the remaining images and rerun the pipeline.

```
grounded view cases/results          decide about the images that wait. Stop it with Ctrl-C
snakemake --cores 4                   or: nextflow run main.nf -resume
```

The second run processes only new or updated decisions. Newly accepted images enter `table.csv`, rejected images leave it, and corrected images use their corrected masks.

## Adapt it to your workflow

- Replace the `segment` step with your own models. In the examples, it copies the sample masks.
- Replace the `measure` step with your downstream analysis. In the examples, `measure.py` calculates the lamella area fraction.
- Change `--object lamella` to match your target structure, as described in [Your folder](../mask_inbox/docs/your-folder.md#class-numbers).
- Update the file extension if your images are not `.tif`.

## Pipeline notes

See [Pipelines](../mask_inbox/docs/pipelines.md) for exit codes, output files, and rerun rules.

- **Check the whole folder together.** Grounded stores one results folder for each image folder rather than checking images in isolation.
- **Keep Nextflow results outside the work directory.** Nextflow discards its work directory between runs, while human decisions must persist. The example writes into `cases` and sets `cache false` because human decisions do not change Nextflow's tracked inputs.
- **Snakemake recreates `table.csv` on rerun.** Grounded regenerates the summary from its persistent results files.

We have not tested these pipelines on a cluster, inside containers, or on Windows, where Nextflow requires WSL.
