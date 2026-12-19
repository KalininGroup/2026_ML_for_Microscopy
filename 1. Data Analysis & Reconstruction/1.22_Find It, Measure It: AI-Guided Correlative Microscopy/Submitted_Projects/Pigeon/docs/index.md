---
sd_hide_title: true
---
# Pigeon

<h1 style="text-align:center;margin-bottom:0">Pigeon</h1>
<p style="text-align:center;font-size:1.2em;opacity:.8">AI-guided correlative microscopy · FusionScope SEM · BSD · EDS · AFM</p>
<p style="text-align:center"><em>Team Pigeon · Machine Learning for Microscopy Hackathon 3 · Challenge “Find It, Measure It” (Quantum Design)</em></p>

Fast electron-microscopy signals (SE, BSD, EDS) are used to **find** relevant features, **explain** their contrast
(composition vs. surface relief) and **recommend** where a detailed AFM or EDS measurement is most valuable —
with the evidence and uncertainty behind every recommendation.

## Explore

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} How it works
:link: pipeline
:link-type: doc
What Pigeon does and every step of the pipeline.
:::
:::{grid-item-card} Installation
:link: installation
:link-type: doc
Requirements, packages and data.
:::
:::{grid-item-card} Running guide
:link: running
:link-type: doc
Every command, its options and outputs.
:::
:::{grid-item-card} Source code
:link: modules
:link-type: doc
Scripts and modules and what each one does.
:::
:::{grid-item-card} Results
:link: results
:link-type: doc
Figures and key numbers for every sample, with a plain-language guide to reading each plot.
:::
:::{grid-item-card} Evidence and limits
:link: PIGEON_EVIDENCE
:link-type: doc
What the brass demonstration does and does not establish.
:::
::::

``` Scope

Pigeon proposes regions of interest and records the evidence behind them. It issues no stage commands, and a human
decides whether to remeasure, check alignment or stop. Registration and EDS stage units remain unverified on the
committed datasets.
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting started

quickstart
installation
running
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: How it works

pipeline
modules
METHODS
results
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Measurement planning

PIGEON_QUICKSTART
PIGEON_EVIDENCE
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

api
```
