# How Valency MCP informed the SEM study

Could perfect search still choose the wrong image? I used Valency MCP to look for false peaks in SEM autofocus. [Query V5](../focus/analysis/literature/All-searches.json) returned [Rudnaya et al. on sharpness measures](https://doi.org/10.1111/j.1365-2818.2010.03383.x) first and [a study of focusing in noisy SEM images](https://pubmed.ncbi.nlm.nih.gov/15283247/) fourth. I separated two questions. Does the score favor the expert setting? Can a controller actually reach it and stop?

## What changed in volume 13

I ranked all 343 recorded settings, then checked the earlier search runs from the same 343 starts. The revised score averages the log of gradient energy at four image scales. All four come from a single acquisition.

| Score | Rank of the expert setting (1 is best) | Exact stops in the earlier search |
|---|---:|---:|
| Original gradient energy | 340 | 0 / 343 |
| Four-scale score | 1 | 82 / 343 |

Across the 40 volumes, the expert setting ranked first in 34 with the original score and in all 40 with the revised score. I selected the score on these data. The example shows why fixing the score alone can leave a search problem. It cannot establish transfer to new specimens.

The later [return rule](../studies/Robustness%20325/finish_policy.py) uses the four-scale score to choose among visited settings. At a cap of 20, its four-request reserve gave 62.95% exact stops against 51.38% for a random choice matched on return cost. That [control](../studies/Robustness%20325/equal_summary.csv) tests the choice of destination. It does not measure a causal effect of Valency on controller performance.

Run `python -I -B docs/check_valency.py` from the repository root. It prints the saved query, papers and every volume whose expert rank changed. It reads the [archived rankings and outcomes](../focus/analysis/literature/recheck.csv) offline. The rows labeled `gradient` and `scale` belong to an earlier study, distinct from Agreement and PPO.

## Search evidence and limits

The [first search log](../control-study/Searches.json) contains two ordered Valency calls, including the queries, requested limits and returned records. The [later literature log](../all-starts/Searches.json) includes the SEM calls V4, V5 and V6. The [contemporaneous source notes](../all-starts/Sources.md) record the rationale. These searches overlap. The table distinguishes a changed comparison from a literature check that supported an existing choice.

| Recorded query | What the search returned | Decision and evidence |
|---|---|---|
| First log, 1. Paired focus, directional sharpness and generalization | DeepFocus at ranks 1–2 and a sharpness comparison at rank 3 | Identify paired defocus as prior art. Measure the incremental value of the learned step in the [controller comparison](../control-study/README.md) and inspect [paired features](../control-study/learn.py). We do not claim to have invented paired probes. |
| First log, 2. SEM-FASTGym specimen cross-validation | DeepFocus at ranks 1–2. No verified volume-to-specimen table in the records we used | Keep field splits and date splits separate. The [metadata audit](../benchmark/screen/map-status.json) records zero verified specimen assignments. The search did not establish that the map cannot exist. |
| V4. Joint correction from paired images | [DeepFocus](https://doi.org/10.1038/s41467-024-45042-3) at ranks 2–3 and [gradient ascent with a learned model](https://doi.org/10.1111/jmi.12419) at rank 4 | Compare correction, search and combinations using the [all-starts protocol](../all-starts/SEM.md) and [policy table](../all-starts/sem/audit.csv). The later [equal-tuning study](../equal_tuning/README.md) tests the two families under the same menu. |
| V5. False maxima, noise and sharpness metrics | [Sharpness function comparison](https://doi.org/10.1111/j.1365-2818.2010.03383.x) at rank 1 and [noisy SEM focusing](https://pubmed.ncbi.nlm.nih.gov/15283247/) at rank 4 | Check the score directly. The four-scale score ranked the expert setting highest on 40/40 volumes versus 34/40 for the original score. Inspect the [per-volume check](../all-starts/sem/recheck.csv) and [implementation](../diagnostics/Window%20325/tune.py). Selection followed inspection of the same volumes. |
| V6. Directional features, focus series and independent samples | DeepFocus at ranks 1–2, hybrid search at 3 and an autocorrelation alternative at 4 | This cross-check reinforced the prior-art boundary. [Published limitations](../all-starts/Sources.md) distinguish those alternatives from our tested policies. We have no separate causal decision to attribute to V6. |

## Check the connection

Open the saved search results and compare titles and ranks with the table. Read [the original objective audit](../all-starts/README.md). Run `python -I -B verify.py --full` from the repository root to check the later controlled comparisons. For a raw-image check of the four-score cache use the [research environment](Reproduce.md). No Valency login or live literature service is needed to read the records.

The search logs document literature retrieval. Valency did not select microscope actions. The later single-probe direction rule came from inspecting failures and comparing independent design proposals. We have no evidence that a Valency search directly produced that rule.
