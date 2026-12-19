# Phase 2 evidence index

[Report](../../../notes/phase2/report.md) · [Independent audit](../../../notes/phase2/audit.md) · [Trial plan](../../../notes/phase2/plan.md) · [Freeze](../../../evaluation/freezes/phase2.json) · [Figures](../../../figures/curated/phase2/README.md)

**Start with [comparison.json](comparison.json)** for presentation tables. The 240-map confirmation,
60-map development diagnostic and 60-map tuning split have distinct roles. Comparisons against the
confirmation baseline use only run `20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3`. Its frozen
decision chooses `a4/direct` on exact recovery after a weighted tie with `a1/extension`.
The cohort is spent. See the report for paired uncertainty, adverse outcomes and scope.

| File | Contents | SHA-256 |
| --- | --- | --- |
| [comparison.json](comparison.json) | Flat table arrays for overall scores, 190 stratum rows, five paired contrasts and 28 distinct replays | `19104c9a06454658a6f0c433b22e0e7148df385fd5da58378a64bbfd2957c943` |
| [holdout.json](holdout.json) | All aggregate groups, run metadata, configurations, timing, scores, bootstraps, sign tests, pair counts and decision | `576a39ed144e968fa7d2656c8cbe30e35226e41c9a1884a51eaa8227f70b6e0a` |
| [confirmation_cost.json](confirmation_cost.json) | Process time, CPU, peak RSS, plan and record digests for the sole joint evaluation | `cbb8bc1be46f051325e852d999eff71ab73fa65a5e538b8c747c18d0ffefa458` |
| [development.json](development.json) | Observed stratum sizes, groups, four finalist and two historical official baseline records | `52f07c86e10a8693d94a466f72e85b575fd19f1b6206101b6318248071be29e1` |
| [tuning.json](tuning.json) | 31 original uses of the common tuning split and 28 exact replays, including every negative control | `747271f2c56cf007ba6197b0694440a7692e163f0c60d36facf477ce1752d8e6` |
| [costs.json](costs.json) | Timings and plan and record digests for all 32 new pre-confirmation runner calls | `b1acc60721137db26ba992fc17376806bd066629531393baac5e846d3cd3465f` |

## Definitions

- The frozen revision is `5c2cd1cced3e16f2385714a33890a387f4a08189`. Dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, protocol `cascade-v1`, starter `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`, uv.lock SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`.
- In the full exports, select `groups["level/profile"][method]`. The key `all/all` is the whole split. Each map appears in one intersection and both relevant margins. Within each split, sum only disjoint cells. Development profiles have unequal denominators.
- Rates, differences and intervals are fractions. Multiply by 100 for percentages or differences in percentage points. `near` and `exact` are unweighted. `weighted_near` combines level rates with weights 1, 2, 3. `ticks` counts earned points out of 480 for confirmation. Count fields end in `_n`.
- MAEs are in degrees for θ and screening units for ε. Ratio accuracy counts exact r. Joint 2σ coverage includes θ and ε. The full widths are 4σ. Null or absent fields are unavailable. Timing is in seconds unless marked. RSS is per-process KiB.
- For a contrast, gains and losses refer to the left method relative to the right. Paired intervals use seed 3102 and 20,000 bootstrap replicates. `fixed_mix_ci95` conditions on both level and profile. Exact-hit differences are descriptive. Only the five frozen weighted contrasts enter the multiplicity correction.
- `historical` groups the four Phase 1 official baselines together with the original IDs and timing. `replays` retains full checksums, seeds and metric dictionaries for each unique spec. Per-run interpretations are in [notes/phase2](../../../notes/phase2/), named by runner ID.

## Verification without new predictions

[Aggregate plotting instructions](../../../figures/curated/phase2/README.md) need only the tracked
tables and locked environment. Full [analysis](../../../notes/phase2/analyze.py) additionally needs
the original completed local records. For authorized lead audit on this unchanged scientific revision,
use new ignored destinations. The second command below reconstructs only the completed cohort from
the existing private key and checks its input digest. Neither command invokes prediction or generates
a cohort. Keep all restricted records local.

```bash
source env.sh
.venv/bin/python -m notes.phase2.analyze dev scratch/phase2/check-dev
.venv/bin/python -m notes.phase2.analyze 20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3 scratch/phase2/check-confirmation
```

The aggregate checksums refer to JSON emitted by the original reviewed analysis. The development
export rechecks sealed tuning digests with no access to tuning labels. See the
[cohort ledger](../../../notes/phase2/20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3.md) for the original run details.
