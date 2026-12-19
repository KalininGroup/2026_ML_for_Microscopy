# How Valency changed the comparison

Would we still need to match individual peaks if a change in the **number** of peaks gave the same warning?

We used Valency MCP to follow papers citing Wei et al. Search Q48 returned [Li et al.](https://arxiv.org/abs/2501.08465) third. They used features of detector outputs, including counts and confidence, to predict detection performance on TEM images of cavities. Our search notes recorded a change to the plan. We would compare against a method using simple detector summaries before crediting the extra image processing.

The paper prompted the question. We chose the specific control during development. We did not reproduce their random forest.

## What happened on the synthetic test

Each ranking kept 3,636 of 4,848 images from 404 held-out scenes. We used the same smoothed detections for scoring. An image passed if its F1 was at least 0.80.

| Ranking | Passing images kept |
|---|---:|
| Starter confidence | 3,521 |
| Spatial agreement between raw and smoothed detections | 3,597 |
| Smallest absolute difference in detection counts | 3,599 |

Spatial agreement kept 76 more passing images than starter confidence. The count comparison used the same two detector runs and kept two more than spatial agreement. Both rankings kept 3,503 of the same images. Of the 133 unique to each ranking, 128 passed for agreement and 130 for counts. We found no evidence that matching coordinates improved image selection over counting. The two-image difference does not establish a reliable advantage for counting either.

This result concerns image selection. A count alone cannot identify which column disappeared. We have no record showing that Valency prompted the later change to crystallographic displacement measurements.

[Original evaluation plan](../studies/benchmark/evidence/atoms/Confirmation.md) · [Count calculation](../studies/benchmark/evidence/atoms/diagnostics.py) · [Pooled and per-noise counts](../studies/benchmark/checks/rankings.csv) · [Scene bootstrap](../studies/benchmark/checks/recalculation.json)

## Searches that led to an experiment

These Valency searches can be traced to a test in this repository.

| Search | What it returned | What it changed |
|---|---|---|
| Q48, papers citing Wei et al. | [Li et al.](https://arxiv.org/abs/2501.08465), third | The count-difference control described on this page |
| V7, repeated acquisitions and registration | [Zhang et al.](https://pubmed.ncbi.nlm.nih.gov/33222719/), third | The separate 500-frame SrTiO₃ series used in the [acquisition check](../studies/acquisition-check/README.md). The record is in [its sources](../studies/acquisition-check/Sources.md) and [search log](../studies/acquisition-check/Searches.json) |

No Valency search fed the thermal study, the cutoff studies, the convergence and defocus check or either app. Those came from the challenge brief, the starter code and the results already in the repository.

One later search also fed a study. A query for statistical detection of atomic columns in STEM images returned Fatermans, Van Aert and den Dekker, [The maximum a posteriori probability rule for atom column detection from HAADF STEM images](https://doi.org/10.1016/j.ultramic.2019.02.003) (Ultramicroscopy 2019). Their idea of comparing models with different numbers of columns led to the evidence score in [repeat-118](../studies/repeat-118/README.md). The score there is a least-squares comparison of three fixed models. It is not their rule and gives no probability.

## Repeat the search and check the counts

1. In a client with Valency MCP enabled, call `get_citing_papers` with `{"paper_id":"37749717","limit":25,"sort_by":"year"}`.
2. Find [OpenAlex W4408133649](https://openalex.org/W4408133649) or arXiv `2501.08465`. A replay returned the same paper third among 12 results. Rankings can change.
3. Open the [search record](valency-searches.json) for the exact calls, returned identifiers, ranks and warnings. These are search hits. We did not read every paper.
4. Run `python -I -B check.py` from the repository root. See the [ranking calculation](../studies/benchmark/atom_check.py) and the pooled row of the counts file. The numerical check works offline.

## Follow-up searches

The two semantic searches in the record raised questions for a future experiment. [Bayesian inference of column positions](https://doi.org/10.1093/jmicro/dfae025) suggests checking how local signal quality affects position uncertainty. [Distribution-free inference with hierarchical data](https://arxiv.org/abs/2306.06342) raises a separate question about coverage on a new specimen when many observations come from one specimen. Neither search establishes calibrated picometre errors on our data.
