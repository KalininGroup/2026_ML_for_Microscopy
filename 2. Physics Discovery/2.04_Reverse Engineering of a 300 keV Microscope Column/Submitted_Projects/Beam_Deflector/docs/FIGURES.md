# Reproduce the figures

[Overview chart](hero.png) · [Worked example](decision.png) · [Main article](Geometry-paper.pdf) · [Analysis](../ANALYSIS.md)

The [comparison script](make_hero.py) reads the saved study tables. Run it from the repository root with Pillow and the fonts shipped with Matplotlib. The reference render used CPython 3.14.0, Pillow 12.1.1 and Matplotlib 3.10.8.

```sh
python -B docs/make_hero.py
```

## Worked example

The left panel shows the projected detector centroids in an idealized fixture. The other panel compares the guarded update with known truth. It is separate from the 63-instrument study. See the [input](../study/examples/measurement-template.json), [coefficients](../study/model.json) and [numerical trace](../study/tests/detached.txt).

The [example script](make_decision.py) redraws this figure locally.

```sh
python -B docs/make_decision.py
```

The [method figure](optics.png) comes from the [article source](../paper/main.tex). Rebuilding plots can change font metrics and byte-level checksums. To preserve the archived copies, rebuild in a separate copy.
