# Reproduce the figures

[Overview chart](hero.png) · [Worked example](decision.png) · [Main article](Sparse-STEM-paper.pdf) · [Analysis](../ANALYSIS.md)

The [comparison script](make_hero.py) reads the saved study tables. Run it from the repository root with Pillow and the fonts shipped with Matplotlib. The reference render used CPython 3.14.0, Pillow 12.1.1 and Matplotlib 3.10.8.

```sh
python -B docs/make_hero.py
```

## Worked example

The circles and diamonds come from the same direct detector at each fraction. Each segment joins the native and noisy readouts. [Source rows](../study/science/data/cnn/emseek.csv) contain aggregate counts. The five masks and decision cutoffs differ.

The [example script](make_decision.py) redraws this figure locally.

```sh
python -B docs/make_decision.py
```

The [method figure](pipelines.png) comes from the [article source](../paper/main.tex). Rebuilding plots can change font metrics and byte-level checksums. To preserve the archived copies, rebuild in a separate copy.
