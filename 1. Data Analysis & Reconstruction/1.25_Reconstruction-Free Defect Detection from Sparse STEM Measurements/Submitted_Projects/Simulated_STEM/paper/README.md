# Direct defect detection in simulated sparse STEM scans

[Two-page summary](../docs/Sparse-STEM-paper.pdf) · [YouTube film](https://youtu.be/cys2e4vzr1Y) · [Optional supplement](../docs/Sparse-STEM-supplement.pdf) · [Source and code](https://github.com/willsuan/sparse-stem-defect-detection)

William Suan · Microscopy Hackathon 3 · Challenge 1.25, proposed by Jie Fan and Hairong Qi

## What can be checked

The [methods and arithmetic guide](METHOD.md) explains how to reconstruct the paper’s counts, timing contrast and F1 difference from the archived tables. The [aggregate table](comparison.csv) and [sampling curves](sampling.csv) are self-contained. The results are from simulations. No trained CNN, end-to-end fitting procedure or equipment test is supplied here.

## Files and build

- [Research article](../docs/Sparse-STEM-paper.pdf) contains two pages including the references. Its source is [main.tex](main.tex), which includes pipeline.tex, table.tex and sampling.tex. The vector drawings use TikZ and PGFPlots.
- [Optional supplement](../docs/Sparse-STEM-supplement.pdf) is an independent one-page document. Its source is [supplement.tex](supplement.tex). Keep this file separate when a two-page limit applies.
- From this directory, run `sh build.sh` with a TeX Live installation that includes pdfLaTeX, newtx, sourcesanspro, tikz and pgfplots. The script compiles each document twice, one pass at a time, with shell escape disabled. It writes diagnostics into build/ and copies the finished PDFs to this directory. Neither source requires external assets or access to the project repository. Dependencies were verified under TeX Live 2025.
- To inspect the exported pages using Poppler, run `pdftoppm -png -r 120 Sparse-STEM-paper.pdf build/main` and `pdftoppm -png -r 120 supplement.pdf build/appendix`.

## What the aggregates describe

The main comparison is the archived, fixed-mask convolutional neural network (CNN) study. It uses 21 previously studied simulated EMSeek originals and two observation conditions. It differs from the runnable physical lattice-reader demonstration. See `study/science/EMSEEK.md` for the evidence and `study/ATTRIBUTION.md` for sources and contributions in the accompanying repository.

- sampling.csv supplies Figure 2. The detector is held fixed to the direct CNN. Both recall and precision compare pooled native and noisy views with the noisy subset alone. These two groups overlap. The inputs correspond to the pooled and read_noise rows in study/science/data/cnn/emseek.csv.
- comparison.csv records the aggregate results in Table 1. direct, local_marked and marked identify the direct, local filling and Fourier filling pipelines, respectively. The latter two always retain observed samples and mask. Each CNN was fitted separately. The measurement grid in Figure 1 is schematic. The study data in Table 1 are pooled aggregates. No raw scan or annotation records, activation traces or CNN weights are included.
- contrasts.csv supplies Figure S1. Values are extracted from study/science/data/cnn/emseek.csv, timing.csv and effects.csv using local_marked as reference, screened subset, pooled noise condition and primary scoring. Each sampling code represents 2.5 percentage points. Signed F1 comparisons are the direct score minus the local score, expressed in percentage points before rounding. Timing is in milliseconds.
- transfer.csv records Table S1. The source is study/science/data/transfer/summary.csv for percent 20 and rule original. A blank alert is a field-level event, distinct from counting individual false calls.
- sites.csv records Table S2, from the supplied-site experiment. The source is follow-up/summary.csv for simulation law B and the direct and completed arms. After local calibration, completion had the highest observed recall among five controls, with 916 correct sites against 914 for direct. The paired 95% interval in follow-up/decision.json compares direct recall with the highest recall among the five controls, reselecting the control within every resample. The two displayed arms alone cannot regenerate that interval. This is a separate paired comparison with one site inspection per field. The two new models share neither the field-wide task nor its performance estimates.

All study values are historical summaries. The document build performs no experiments or network activity.

## Compare the rebuilt PDFs

After running the build, compare the local outputs with the reading copies. A different TeX distribution or font version may change the bytes.

```sh
cmp Sparse-STEM-paper.pdf ../docs/Sparse-STEM-paper.pdf
cmp supplement.pdf ../docs/Sparse-STEM-supplement.pdf
```
