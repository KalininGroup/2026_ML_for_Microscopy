# Research archive

This is the record of the completed study. The [project overview](../README.md) summarizes the results. Use the [reproduction guide](../docs/reproduction.md) for current commands. Dated plans, assignments and handoffs preserve the knowledge and permissions at the time of each run. They do not authorize new work.

## Phase 1 · Independent studies

| Method | Report | Design and run record | Implementation | Evidence |
| --- | --- | --- | --- | --- |
| A1 | [Calibration](a1/REPORT.md) | [Plan](a1/PLAN.md) · [Lock](a1/LOCK.md) · [Ledger](a1/REPORT.md#chronological-ledger) | [Code](../approaches/a1/) · [Configs](../configs/a1/) | [Tables](../results/curated/a1/README.md) · [Figures](../figures/curated/a1/README.md) |
| A2 | [Template weights](a2/report.md) | [Plan](a2/plan.md) · [Ledger](a2/ledger.md) | [Code](../approaches/a2/) · [Configs](../configs/a2/) | [Tables](../results/curated/a2/summary.md) · [Figures](../figures/curated/a2/CAPTIONS.md) |
| A3 | [Physical features](a3/report.md) | [Preregistration](a3/prereg.md) · [Log](a3/log.md) · [Ledger](a3/ledger.md) | [Code](../approaches/a3/) · [Configs](../configs/a3/) | [Tables](../results/curated/a3/) · [Figures](../figures/curated/a3/README.md) |
| A4 | [Classifier](a4/report.md) | [Ledger and decision](a4/ledger.md) | [Code](../approaches/a4/) · [Configs](../configs/a4/) | [Tables](../results/curated/a4/summary.md) · [Figures](../figures/curated/a4/README.md) |

Each method folder here includes its archived assignment and run notes. Date-stamped filenames key the original tuning records to their curated outputs. The [lead audit](phase2/audit.md) qualifies the original hypotheses, including the A2 coverage argument, A3 bracket revision and A4 iteration cap.

## Phases 2–4 · Decisions and custody

| Phase | Start here | Trace the result |
| --- | --- | --- |
| 2 · Joint comparison | [Audit](phase2/audit.md) · [Report](phase2/report.md) | [Plan](phase2/plan.md) · [Formal freeze](../evaluation/freezes/phase2.json) · [One confirmation run](phase2/20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3.md) · [Results](../results/curated/phase2/README.md) · [Figures](../figures/curated/phase2/README.md) |
| 3 · Official predictions | [Blind handoff](phase3/handoff.md) | [Plan](phase3/plan.md) · [Frozen config](../configs/a4/direct.json) · [Rebuild](../scripts/rebuild_a4.py) · [One-pass packaging](../scripts/blind.py) |
| 4 · Real spectra | [Report](phase4/report.md) · [Handoff](phase4/handoff.md) | [Plan](phase4/plan.md) · [Method](phase4/methods.md) · [Seal](phase4/freeze.json) · [Log and failed checks](phase4/log.md) · [Code](../approaches/phase4/) · [Tables and figures](../results/curated/phase4/README.md) |

The [31 tuning runs](../results/curated/phase2/tuning.json) and 28 distinct replays reuse the same 60 maps. The [development diagnostics](../results/curated/phase2/development.json) and [independent synthetic confirmation](../results/curated/phase2/holdout.json) are separate populations. Replaying a configuration does not increase the sample size.

## Software boundaries

The [synthetic generator](../src/synthetic.py), [isolated evaluator](../evaluation/), [shared tests](../tests/) and [method code](../approaches/) retain their original paths. Historical provenance checks compare both paths and bytes. [Release utilities](../release/) operate separately. Local runs, model weights, submission files and the root assignment stay outside Git. The [protocol](../docs/protocol.md) defines population access and the [working agreement](../AGENTS.md) defines ownership.
