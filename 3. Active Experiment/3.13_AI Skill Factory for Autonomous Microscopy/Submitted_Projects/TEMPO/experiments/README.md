# experiments/ — genuine historical records (do not edit)

| Folder | What it is | Status |
|---|---|---|
| `refined_factory/records/adaptive-01`, `full-01` | the Refined-era LLM factory: every prompt, model reply, usage record, oracle verdict, simulator result and sha256 manifest | **historical** (replayed by `python -m factory replay`) |
| `refined_factory/code/` | the earlier factory scripts (`synthesize.py`, `adaptive.py`, `twin_repair.py`, …) | **historical**; superseded by `factory/`, kept for provenance. `claude_model.py` reads a key from `.env`; no key is included anywhere |
| `refined_factory/baseline_generated_skills/` | the 17-frame team reference used as the autofocus baseline | historical |
| `refined_factory/trials.csv`, `*_historical.md` | per-trial table and the old README/write-up | historical |
| `control_v4/raw`, `logs`, `configurations`, `scripts` | all 49 recorded Control V4 sessions (46 valid, 3 `observer_invalid`), logs, checksums, provenance, harness scripts | **historical evidence for the current skills** |
| `control_v4/original/` | the pre-V4 controllers (rollback; arm A of the comparison) | historical |
| `control_v4/docs/` | the V4 reports (`FINAL_REPORT`, `FAILURE_ANALYSIS`, `LIMITATIONS`, …) | historical |
| `pilot/dashboard_evidence.json` | the embedded dashboard evidence: V4 group results and the height-repair pilot (baseline + retry1, prompt, answer, tokens) | historical |

| `control_v5/` | the Vision V5 detector study: raw integrated sessions, results, reports, `factory_support/` (development knowledge base; never a runtime input) | **evidence for the V5 detector** |
| `compat_20261217/` | live twin runs on both benchmark profiles, C2 calibration, deterministic compat repair, factory loop with recorded replies on the live twin | **evidence for V5.1** |

| `tempo_20261217/` | 17 December checks: recorded model replies re-run through the current factory on the public twin (`factory_loop_public/`), STEM probe for the C2 centre (`c2_adaptive/`, negative result), simulated twin frames used in figures (`twin_images/`), particle attempt that ran out of memory (`runs/`) | **evidence for the TEMPO release** |

Folder names from earlier phases (PARALLAX, MICRA, Refined, Control V4, Vision V5) are kept so that recorded hashes still match.

The **current** implementation is `skills/` (release V5.1-public) plus `factory/`.
