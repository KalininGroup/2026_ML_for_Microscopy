# Reproduce the figures

[Overview chart](hero.png) · [Worked example](decision.png) · [Main article](Holography-paper.pdf) · [Analysis](../ANALYSIS.md)

The [comparison script](make_hero.py) reads the saved study tables. Run it from the repository root with Pillow and the fonts shipped with Matplotlib. The reference render used CPython 3.14.0, Pillow 12.1.1 and Matplotlib 3.10.8.

```sh
python -B docs/make_hero.py
```

## Worked example

The image strips and scores are generated from the two deterministic [example sequences](../study/Replay.ipynb). Only the waiting policy acquired pairs beyond four. Inputs and plotting scales are fixed. The [magnetite reference figure](origins.png) is adapted from the recordings credited in [sources and transformations](../study/ATTRIBUTION.md).

Use the [notebook environment](../study/README.md) for this figure, with Matplotlib installed. The [example script](make_decision.py) redraws this figure locally.

```sh
python -B docs/make_decision.py
```

The [method figure](origins.png) comes from the [article source](../paper/main.tex). Rebuilding plots can change font metrics and byte-level checksums. To preserve the archived copies, rebuild in a separate copy.
