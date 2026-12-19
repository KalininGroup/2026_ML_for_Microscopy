# Phase 2 comparative figures

These original graphics summarize run `20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3` from
[the frozen joint evaluation](../../../evaluation/freezes/phase2.json) on 17 December 2026.
Each pipeline saw the same 240 fresh *cascade-v1* simulations, drawn with replacement from the
same 86 IPT templates. The 81 distinct parameter triples observed here include repeated targets.
The [report](../../../notes/phase2/report.md) gives the selection rule and limitations.

| Figure | Reading guide | Editable vector | 2816 × 1584 |
| --- | --- | --- | --- |
| 1 · Recovery | Diamonds show weighted near hits over 480 points. Whiskers are pointwise 95% percentile intervals. Squares and circles show pooled exact and near rates out of 240. Axes show the upper portion of each scale. | [SVG](01-recovery.svg) | [PNG](01-recovery.png) |
| 2 · Paired differences | The first four comparisons use the official baseline. The last compares the two prespecified methods. Units are percentage points. Thick and thin bars show 95% and Bonferroni 99% percentile intervals. Teal marks resolved directions under both criteria. Holm p values use a two-sided weighted sign test. | [SVG](02-paired.svg) | [PNG](02-paired.png) |
| 3 · Difficulty and distortion | Near and exact rates within each level (80) or family (60), with near shading from 75% to 100%. The two partitions overlap. | [SVG](03-strata.svg) | [PNG](03-strata.png) |
| 4 · Hard maps | Raw near and exact counts, 20 maps per family. The near color scale spans 10–20 here. A1 and A4 trade two near hits between the mixed and miscalibrated families. | [SVG](04-hard.svg) | [PNG](04-hard.png) |
| 5 · Errors and cost | Pooled mean absolute errors in 0.001° and ε units, ratio mistakes out of 240, and seconds to predict 240 cases, including setup and CSV sealing. Teal identifies each observed minimum. | [SVG](05-errors-time.svg) | [PNG](05-errors-time.png) |

The [analysis](../../../notes/phase2/analyze.py) uses 20,000 paired bootstrap draws within
difficulty, seed 3102. All counts, cells and times are descriptive. Timing has one observation
per method. No subgroup tests. Rounding in the graphics is for display.

## Regeneration

Use the project root and a fresh destination in scratch. The [script](../../../notes/phase2/figures.py)
reads only the three reviewed aggregate tables under results/curated/phase2.
It checks the totals and independently enumerates sign multiplicities. No model, run directory
or holdout key is required. The SVGs use live DejaVu Sans text. The PNGs preserve the exact layout.

```bash
source env.sh
.venv/bin/python -m notes.phase2.figures scratch/phase2/new-render
```

[Rendering log and hashes](../../../notes/phase2/2f84a0cffd374488b84cbdd4619a6a86.md)
· [Flat comparison tables](../../../results/curated/phase2/comparison.json)

## Credit and scope

Derived statistics and new graphics by the Cascade Hunters project.
The [pinned dataset card](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/blob/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/README.md)
credits [Omniscale AI, tbg-ipt](https://github.com/omniscale-ai/tbg-ipt) and identifies the
generated IPT and pseudo data as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See G. Rai, L. Crippa et al., *Phys. Rev. X* **14**, 031045 (2024) and D. Călugăru et al.,
arXiv:2303.03429 for model and parameter provenance. The
[pinned starter](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d)
is distributed under MIT. No spectra, experimental panels or third-party artwork appear in these figures.
These are local deliverables. Publication and submission remain pending.
