# PhysAudit · Autonomous Literature-Grounded AI Scientist for Digital Twin Validation

[![Code license: AGPL v3](https://img.shields.io/badge/license-AGPL_v3-blue.svg)](LICENSE)
[![Content license: CC BY-SA 4.0](https://img.shields.io/badge/content-CC_BY--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

**Team:** TEAM ONE · Machine Learning for Microscopy Hackathon 3 (Challenge 4: TEM-view Physics Audit)

**Can an AI scientist tell when its microscope is wrong—and fix it?** Given only the official [Challenge 4 brief](data/vendor/TEM-view-hackathon-2026/challenges/04-physics-audit/README.md), live **Valency MCP** literature retrieval, and a kernel-locked black-box sandbox around [TEM-view](https://github.com/Advanced-EM/TEM-view) (`54f8bba`), our autonomous AI scientists discovered **15 distinct defects across all 6 microscopy domains**—from missing dynamical silicon double-diffraction and Debye–Waller potential non-conservation to missing STEM chromatic aberration and detector shot noise—and autonomously generated verified JavaScript patches passing **107/107** simulator regression controls.

[**2-Page Report (PDF)**](docs/PhysAudit_Report.pdf) · [**LaTeX Source**](docs/report.tex) · [**Valency Literature Log (143 records)**](provenance/PROVENANCE.md) · [**Issue Drafts (15)**](issues/README.md) · [**v3 Campaign Scorecard**](results/unhobbled/REPORT.md)

---

## Architecture: Closed-Loop Autonomous Validator

```text
  Valency MCP (live literature) ──► SHA-256 Pre-Registered Hypothesis ──► libseccomp Black-Box Sandbox
                                                                                  │  (temview_kit + abTEM)
                                                                                  ▼
  Phase 2 Verified JS Patch ◄── Hard Evidence Lock ◄── Live Independent Peer Review (accept / revise / reject)
    (107/107 controls pass)       (zero source leak)       (independent witness + null control)
```

1. **Zero-leak black-box discovery:** During discovery, the agent has **no access** to `TEM-view/js/`, past findings, or any bug catalog. Every analysis script runs inside an isolated `libseccomp` default-deny Linux worker that blocks filesystem opens, shell execution, and networking; only the parent broker invokes public `temview_kit` methods and CPU `abTEM` multislice oracles.
2. **Literature-grounded pre-registration:** Every formal hypothesis links to a live **Valency MCP** literature passage (`semantic_search_papers` / `get_paper_by_id`) and locks its signed discrepancy metric, tolerance, and sampling controls under a SHA-256 digest before measurement ([143 archived decisions across 40 papers](provenance/PROVENANCE.md)).
3. **Live peer review & scientific self-correction:** Each submitted finding is re-executed on a fresh instrument and immediately challenged by an independent black-box peer reviewer (`accept`, `revise`, or `reject`). Investigators can refine overbroad claims (`revise → accept`) or abandon confounders (`reject`) mid-run—yielding **zero false positives** surviving review.
4. **Gated autonomous repair:** Only after passing live peer review and fresh replication does Phase 2 unlock read-only `TEM-view/js/` access in a disposable git archive to localize the root cause and verify a minimal patch against the finding’s reproduction, the independent witness and null control, and all **107/107** simulator regression controls.

---

## Unhobbling the Harness (`v1 → v2 → v3`) & Model Comparison

Following Anthropic’s [*Unhobbling Agent Harnesses*](https://claude.dev/blog/unhobbling-agent-harnesses/), we use **one general frontier scientist per model** (no fixed specialist sub-agent silos) and remove counterproductive legacy shackles—cramped turn/acquisition limits, rigid JSON-only output formatting, per-turn countdown anxiety, and silent post-hoc rejection—while preserving hard structural integrity boundaries (the `libseccomp` sandbox, SHA-256 pre-registration, and the Phase 2 source gate).

![Unhobbling progression from v1 to v3 and Phase 2 autonomous JS patch matrix](results/unhobbled/comparison.png)

| Harness Generation | Key Design Changes | Sonnet 5.5 | Opus 5.5 | Fable 5.2 | Distinct Bugs (Union) |
|---|---|---:|---:|---:|---:|
| **v1 · Hobbled** | 50 acq, 18 turns, single-turn JSON, default effort | 1 | 1 | 1 | **2** |
| **v2 · Native Tools** | 100 acq, 40 rounds, `effort=high`, caching, silent post-hoc referee | 2 | 2 | 3 | **5** |
| **v3 · Unhobbled + Live Peer Review** | 300 acq, 75 rounds, capped `explore`, calm checkpoints, **live `accept/revise/reject` peer review** | **4** | **7** | **4** | **11** |

### Harness v3 Model Comparison (`$23.23` total campaign spend)

| Investigator | Domains Audited | Peer-Reviewed Accepted | Live `revise → accept` | Rejected | Phase 2 Patches Passed | Discovery + Review | Total USD |
|---|---|---:|---:|---:|---:|---:|---:|
| [Sonnet 5.5](results/unhobbled/sonnet.json) | **6/6** | **4** | 0 | 0 | **7/7** | $1.86 | **$2.35** |
| [Opus 5.5](results/unhobbled/opus.json) | **6/6** | **7** | 2 | 1 | **6/7** (+1 design decline) | $5.71 | **$6.33** |
| [Fable 5.2](results/unhobbled/fable.json) | **6/6** | **4** | 1 | 0 | **6/7** (+1 design decline) | $10.51 | **$14.55** |

- **19/21 autonomous Phase 2 patches passed on the first `apply_fix` attempt** (0 refusals, 0 failed patches), each passing its own reproduction, independent witness & null control, and all `107/107` regression controls.
- **Engineering judgment:** On `magCal` (#15), both **Opus 5.5** and **Fable 5.2** inspected `js/profile.js:11` (`magCal = true / nominal field of view`), recognized that the optics code is internally consistent and only the UI label is misworded, and **independently declined to modify physics code**.
- **From-scratch theory solver:** Fable 5.2 wrote a **Bloch-wave dynamical diffraction solver from scratch** inside the sandbox and caught the missing Si `[110]` `002` double-diffraction reflection (`0.209` Bloch / `0.231` independent `abTEM` vs. a TEM-view median of `0.00035` at 1000 mm (`0.00009`–`0.00042` over nine camera and integration settings)—a `550–2,600×` discrepancy, about `660×` at the median).

---

## Unified Catalog of Verified TEM-view Defects (15 Issues Across All 6 Domains)

Every defect below is independently reproduced on pinned TEM-view (`54f8bba`), backed by analytical theory and/or `abTEM` multislice controls, and paired with a standalone reproduction script and root-cause fix (`01–11` all verified individually and combined against `107/107` controls).

| # | Domain | Defect | Quantitative Evidence & Impact | Repro & Verified Patch |
|---|---|---|---|---|
| **01** | Optics | **Lens-current relativistic overweighting** | Matched 300 kV settings give `122.69` vs. `141.80 Å` RMS focal spread; reduces graphene first-ring amplitude by **37.4%** in matched `abTEM` multislice. | [Report](findings/01-lens-current/REPORT.md) · [Patch](patches/01-lens-current.patch) |
| **02** | Detectors | **Missing shot noise in six modes** | TEM, HAADF-STEM, SAED, CBED, 4D-STEM (`6.55M` cube values), and Ronchigram exports equal ideal arrays under `realistic=True` (`0` noise at `10–1000 e⁻/Å²`). | [Report](findings/02-realistic-image-noise/REPORT.md) · [Patch](patches/02-realistic-image-noise.patch) |
| **03** | Probe | **Unlabelled coherent-only STEM probe export** | Exported probe stays bitwise fixed at `0.522 Å` from `0.05` to `3 Å` source FWHM while silicon scan contrast drops `40%`, understating effective width by `2.60 Å`. | [Report](findings/03-stem-probe-readout/REPORT.md) · [Patch](patches/03-stem-probe-readout.patch) |
| **04** | Detectors | **Frozen repeated exposures in OAH & LTEM** | Single frames have plausible Poisson noise, but 4 consecutive exposures are bit-identical—4-frame averaging RMS stays at **100%** instead of **50%**. | [Report](findings/04-frozen-exposures/REPORT.md) · [Patch](patches/04-frozen-exposures.patch) |
| **05** | Scripting | **4D-STEM convergence state readback stale** | Setting `30 mrad` in 4D-STEM forms a `29.70 mrad` disc while `state()["convergence_mrad"]` still reports the prior STEM value (`17 mrad`, `76%` inverse-angle error). | [Report](findings/05-4d-convergence/REPORT.md) · [Patch](patches/05-4d-convergence.patch) |
| **06** | Ronchigram | **Uncalibrated fixed alignment aperture** | Ronchigram uses a separate `~45 mrad` alignment aperture independent of `convergence_mrad` with no angular calibration exported. | [Report](findings/06-ronchigram-aperture/REPORT.md) · [Patch](patches/06-ronchigram-aperture.patch) |
| **07** | Diffraction | **Missing silicon `002` double diffraction** | At 20 nm Si `[110]`, `I(002)/I(111)` is `0.000143` vs. `0.209` (Bloch waves) and `0.231` (`abTEM`)—over **1,000×** too weak because `computeDiff()` stays kinematical. | [Report](findings/07-silicon-double-diffraction/REPORT.md) · [Patch](patches/07-silicon-double-diffraction.patch) |
| **08** | Contrast | **HAADF/ADF per-frame max normalization** | A 4× thickness jump (`4 → 16 nm`, confirmed internally by He-bubble dips) changes the exported matrix level by only `0.3%`, erasing inter-frame scale. | [Report](findings/08-haadf-normalization/REPORT.md) · [Patch](patches/08-haadf-normalization.patch) |
| **09** | Diffraction | **Debye–Waller thermal Gaussian non-conservation** | Heating Au `[001]` from `10 → 900 K` makes `(200)` **19.6% brighter** (`1.196×`) because unit-peak Gaussian splatting grows integrated potential $\propto \sigma^2(T)$. | [Report](findings/09-debye-waller/REPORT.md) · [Patch](patches/09-debye-waller.patch) |
| **10** | Spectroscopy | **EELS `meta["t_over_lambda"]` ignores β** | Sweeping collection angle `5 → 100 mrad` moves spectrum log-ratio `0.342 → 0.572` while exported `t_over_lambda` stays frozen at `0.434` (`+27%` to `−24%` error). | [Report](findings/10-eels-collection-angle/REPORT.md) · [Patch](patches/10-eels-collection-angle.patch) |
| **11** | Probe/Optics | **STEM ignores chromatic aberration (`Cc · dE`)** | Increasing focal spread **460×** (`1.65 → 759 Å`) leaves graphene `2.13 Å` HAADF amplitude stuck at `1.001` (vs. `0.047` theory) and probe peak bitwise frozen. | [Report](findings/11-stem-chromatic/REPORT.md) · [Patch](patches/11-stem-chromatic.patch) |
| **12** | Scripting | **Hidden calibration miscalibrations leak in `meta`** | `meta` directly exposes `camera_length_mm_true`, `ellipticity`, and `magCal`-scaled `pixel_A`, leaking hidden calibration errors meant to be measured. | [Lock & Repro](results/unhobbled/locks/opus-58/repro.py) |
| **13** | Dose/Damage | **LN2 cryo holder drops $k$-dependent damage** | Under the LN2 holder, high-$k$ Fourier amplitude stays flat/rising with dose while room-temperature damage fades high spatial frequencies properly. | [Lock & Repro](results/unhobbled/locks/opus-74/repro.py) |
| **14** | Diffraction | **CBED ignores `convergence_mrad`** | CBED disks keep a fixed `~4 mrad` radius and bit-identical patterns at `4` vs. `8 mrad` convergence settings. | [Lock & Repro](results/unhobbled/locks/opus-90/repro.py) |
| **15** | Calibration | **`magCal` UI label contradicts internal FOV scaling** | `fovA()` multiplies FOV by `magCal` (scaling features by `1/magCal`), opposite its `"Magnification calibration (true / nominal)"` UI label. | [Lock & Repro](results/unhobbled/locks/fable-78/repro.py) · [Patch](results/unhobbled/locks/fable-78/sonnet.patch) |

![Silicon 002 double-diffraction discrepancy against Bloch-wave and abTEM references](findings/07-silicon-double-diffraction/figure.png)

---

## Controls, False-Positive Suppression & Synthetic Ablation

- **107 passing physical controls verified and preserved after patching:** Thon-ring minima (`18/18` uncorrected, `22/23` corrected), extended Scherzer readback (`18/18`), partial spatial coherence envelope (`18/18`, max error `0.56%`), zero-current energy & HT focal-spread terms (`6/6`), graphene SAED reciprocal scale (`8/8`), resolved 4D pupil discs (`7/7`), conventional STEM convergence state (`4/4`), and EELS/EDS/OAH/LTEM single-frame Poisson variance–mean slopes (`0.998–1.073`).
- **False alarms caught mid-run:** Saturated EELS zero-loss peaks (agent lowered beam current and recovered slope `0.989`), finite-slab Au `110` extinction assumptions, EDS live-view accumulation, and sub-5 px / beyond-0.8×Nyquist sampling artifacts.
- **Paired synthetic ablation (`make eval`, 12 seeds × 8 twins):** Literature-grounded predictions + sampling controls achieve **95.2% targeted bug detection with 0.0% false positives**, versus **12.5% FP** without sampling controls and **50–100% FP** for ungrounded sweepers ([eval_summary.json](results/eval_summary.json)).

![Detection and false positives by strategy across 12 paired synthetic seeds](results/eval.png)

---

## Repository Layout

- `docs/` — 2-page report (`PhysAudit_Report.pdf`, `report.tex`), brand assets and figures generated by `scripts/make_report_figures.py`.
- `findings/01..11-*/` — Standalone `REPORT.md`, `repro.py`, `data.json`, and `figure.png` for each promoted defect.
- `patches/01..11-*.patch` — Minimal, independently and jointly verified JavaScript fixes for `TEM-view` (`54f8bba`).
- `issues/` — GitHub "Physics bug" issue drafts for all 15 findings ([index](issues/README.md)).
- `provenance/` — Append-only Valency MCP log (`provenance.jsonl`) and unified readable log ([PROVENANCE.md](provenance/PROVENANCE.md)).
- `src/mic3/` — Core validator framework (`validator/` sandbox, peer review, repair, replay; `audit/` pre-registration gate & physics controls; `evals/` synthetic benchmark; `mcp_server.py` stdio MCP server).
- `campaign/` — Entry points for the v3 audit (`run_unhobbled.py`), scoring and provenance of saved runs, patch verification, and MCP / `abTEM` replays; `specs/` holds the pre-agent Stage A evidence inputs.
- `results/` — Sealed transcripts, locks, patches, and scorecards across `v1` (`validator/`), `v2` (`native/`), `v3` (`unhobbled/`), `eval_summary.json`, and `patch_validation.json`.

---

## Reproduce & Run

Requires Linux (with `libseccomp.so.2`), Python 3.13, Node.js 20+, Git, Make, and `uv`. Skip the clone commands if `./data/vendor/` is already populated.

```bash
mkdir -p data/vendor
git clone https://github.com/Advanced-EM/TEM-view.git data/vendor/TEM-view
git -C data/vendor/TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git data/vendor/TEM-view-hackathon-2026
git -C data/vendor/TEM-view-hackathon-2026 checkout 8cc3755640e0c2b881a4c56113390a2a989ed2cc
uv sync --extra dev
```

### Offline Verification (Zero API Credentials Required)

```bash
make test               # 104 unit, sandbox, and archive-integrity tests
make verify-v3          # verify all v3 seals, receipts, live reviews & 19/21 passing patches
make findings           # reacquire all 11 standalone findings/*/repro.py scripts live on TEM-view
make multislice         # independent CPU abTEM graphene propagation control
make verify-patches     # apply all 11 patches individually & combined against 107/107 controls
make eval               # 12-seed paired synthetic benchmark
make replay-mcp         # deterministic stdio MCP protocol & pre-registration gate check
make report-figures     # regenerate docs/figures/*.png from saved results
make report             # recompile docs/PhysAudit_Report.pdf (needs lualatex + Geist/Newsreader fonts)
```

### Launch a Fresh Autonomous Audit (Paid API)

Requires `CLAUDE_API_KEY` and `VALENCY_TOKEN` in `.env` (or environment):

```bash
# Run Harness v3 discovery + live peer review + Phase 2 autonomous repair across all 3 models
uv run --extra dev python campaign/run_unhobbled.py \
  --paid --models sonnet,opus,fable \
  --output runs/fresh-v3 \
  --budget-usd 30 \
  --repair
```
