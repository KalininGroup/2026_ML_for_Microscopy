# Know when to stop — Challenge 3.19, Microscopy Hackathon 3

**Question.** From cheap SEM views, estimate the eutectic-carbide area
fraction in high-chromium cast iron — and know when the measurement is
trustworthy enough to stop imaging.

12 regions, 3 specimens (AsCast, Q980_0h_WC, Q980_9h_AC), SE/BSE ×
low/high dwell. Every AI result is **leave-one-specimen-out (LOSO)**:
the test specimen is never seen in training. All headline methods use
only the two cheap low-dwell views (mean imaging cost 0.84 µs·Mpx,
vs 21.81 for buying all four views, which still errors 13.03 pp).

## Headline result: fix the estimator, not the image budget

![Headline progression](figures/headline_progression.png)

**15.67 → 7.54 → 6.18 → 5.40 → 5.11 → 5.07 → 4.58 pp**, all at
imaging cost 0.84 µs·Mpx.

| Method | Error (MAE, pp) | Within 5 pp |
|---|---:|---:|
| Starter (binary Otsu, low views) | 15.67 | 3/12 |
| Classical SE 3-class Otsu (no fitted parameters) | 7.54 | 6/12 |
| U-Net ensemble (2 seeds, LOSO) | 6.18 | 6/12 |
| µSAM ensemble (2 seeds, LOSO, no prompts) | 5.40 | 7/12 |
| Hybrid U-Net + µSAM ensemble (2 seeds, LOSO) | 5.11 | 7/12 |
| Synthetic-pretrained hybrid ensemble (2 seeds, LOSO) | 5.07 | 7/12 |
| **Final mixed-synthetic hybrid ensemble (4 seeds, LOSO)** | **4.58** | **7/12** |

Binary thresholding fails because the material has more than two
phases: a two-way split must merge carbide with a neighbouring phase
or split it. A 3-class multi-Otsu on the cheap SE view (darkest class
= carbide) halves the starter error with no fitted parameters. A U-Net
on the same two cheap views improves it further; a fine-tuned µSAM
model (pretrained microscopy Segment Anything encoder, **no prompts,
no held-out-mask information**) improves it again; a jointly trained
hybrid (specialist U-Net branch + µSAM branch, pixel-level fusion, not
simple averaging) reaches 5.11 pp; synthetic SEM pretraining reaches
5.07 pp. The final run — 4 seeds, mixed synthetic+real training
throughout with a short real-only finish, a harder synthetic
distribution, and rotation/flip test-time augmentation — reaches
**4.58 pp** on the predeclared soft-fraction endpoint (seeds
4.59 / 4.08 / 4.44 / 5.45 pp; hard-threshold MAE 4.15 pp is
secondary only; mean IoU 0.799, Dice 0.885). It met the predeclared
success criteria: beat 5.07 pp, improve AsCast, no specimen collapse.
Code is in `code/final_mixed_synthetic/`, results in
`results/*final_mixed_synthetic_gpu_v1*`.

## Synthetic data: mixed training, harder distribution

![Final synthetic SEM panels](figures/synthetic_panels_final.jpg)

The generator uses broad, fixed domain randomisation, identical in
every fold and using no real image, mask or specimen appearance, so
there is no held-out leakage path. It creates irregular carbide
networks and colony lamellae with an intermediate phase and paired
SE/BSE renderings from the same known mask. The final distribution is
harder: most examples have 50–68% carbide, SE contrast is frequently
weak or even reversed (etch relief is not composition), while BSE
contrast is stronger and never reversed. Unlike the earlier
pretraining-only run, synthetic examples are interleaved with real
examples throughout training (real, real, synthetic), followed by a
short real-only finish, so the synthetic prior is not forgotten during
fine-tuning. The µSAM encoder is frozen on synthetic steps.

## Where it wins and loses

![Per specimen](figures/per_specimen.png)

The final run improves AsCast from 10.39 to **9.57 pp** and
Q980_0h_WC from 2.88 to **2.22 pp**, with Q980_9h_AC essentially
unchanged (1.94 → **1.96 pp**). AsCast remains the clear weakness
(classical still achieves 8.02 pp there) and is systematically
under-estimated; worst region AsCast_Detail_Nital is 14.90 pp.
Specimen shift — not average accuracy — remains the main weakness.
Simple averaging of SAM/U-Net/classical did not help (5.62–5.70 pp);
pixel-level fusion did. See `NEGATIVE_RESULTS.md`.

## Knowing when to stop — the honest part

Uncertainty signals rank errors reasonably (final run: ambiguous mass
Spearman 0.61, classical disagreement 0.54, seed probability std
0.52), but a stopping threshold calibrated on other specimens does
not transfer safely. For the final model, LOSO-calibrated acceptance
at 5 pp tolerance: seed probability std accepts 10/12 regions at
4.83 pp accepted MAE with a **0.40 wrong-stop rate**; entropy and
ambiguous mass accept 8/12 at 5.76 pp with 0.50 wrong-stop; branch
disagreement accepts 5/12 at 8.09 pp with 0.60 wrong-stop. Stopping
is therefore **not solved**. Our held-out stopping claim remains the
conservative classical calibrated policy: **accepts 1/12 regions at
3.19 pp with zero wrong-stops**. Ranking risk is not calibrated
trust — that gap, across specimens, is the open problem this entry
exposes.

## How this maps to the Challenge 3.19 card

- **Estimate fraction + report uncertainty + accept/request/flag:**
  the workflow starts from BSE-low, requests the cheap SE-low view,
  estimates carbide fraction (final hybrid, 4.58 pp), reports
  uncertainty (disagreement, entropy, ambiguous mass, seed std), and
  accepts or flags. Per-region decisions, costs and wrong-stops are
  in `results/FINAL_DECISION_TRACE.csv`.
- **Registered SE/BSE × low/high dwell:** all 48 images are used in
  baselines/replay; the headline estimator uses only the two cheap
  low-dwell views because high dwell does not pay for its cost here.
- **Robust measurement first, then acquisition replay:** classical
  estimator and LOSO-calibrated accept/flag precede the AI stages;
  sequential decisions are replayed over recorded views in
  `ACQUISITION_REPLAY.md`.
- **Error, coverage, wrong-stop, cumulative cost vs fixed and
  random acquisitions:** full table in `ACQUISITION_REPLAY.md`
  (training-average sanity baseline 14.26 pp; always-low 15.67;
  always-high 14.48; always-all-4 13.03 at cost 21.81; random
  upgrades 15.05 at cost 5.66; final hybrid 4.58 at cost 0.84).
- **Held-out specimens:** leave-one-specimen-out throughout.
- **Extra observations:** SE-low request helped in 9/12 regions;
  high-dwell pair would have helped vs classical in only 2/12;
  all-4 mean beats the final hybrid in 0/12.
- Requirement-by-requirement audit: `CHALLENGE_AUDIT.md`.

## Repository layout

- `ONE_PAGE_OVERVIEW.md` — one-page overview (backup).
- `NEGATIVE_RESULTS.md` — what did not work, and why it matters.
- `ACQUISITION_REPLAY.md` — strategy comparison (error, coverage,
  wrong-stop, cumulative cost) vs fixed/random acquisitions.
- `CHALLENGE_AUDIT.md` — requirement-by-requirement audit vs the
  challenge card.
- `results/FINAL_DECISION_TRACE.csv` — 12-region accept/request/flag
  trace under conservative classical and final seed-std rules.
- `figures/` — headline progression, per-specimen chart, synthetic
  SEM panels, SE vs BSE diagram, classical cost–error plot.
- `results/` — per-region CSVs and summaries for classical v2, U-Net
  (`ai_gpu_v1`), µSAM (`sam_gpu_v1`), hybrid (`hybrid_gpu_v1`),
  synthetic-pretrained hybrid (`synthetic_hybrid_gpu_v1`) and final
  mixed-synthetic hybrid (`final_mixed_synthetic_gpu_v1`), plus the
  classical decision trace.
- `code/classical/` — multi-Otsu estimator, uncertainty, calibration,
  stopping policies, notebook.
- `code/unet/`, `code/sam/`, `code/hybrid/`,
  `code/synthetic_hybrid/`, `code/final_mixed_synthetic/` — GPU
  experiments (Colab notebooks + modules). AI runs are seed-variable
  on GPU; classical results reproduce exactly.

## Caveats — read before quoting

- 12 regions / 3 specimens only. Estimator choices were exploratory
  (selection bias); each AI endpoint was predeclared within its
  experiment. Exploratory gates/blends are labelled as such and are
  not quoted as results. In particular the seeds-(0,1) subset
  (4.28 pp) is **not** the headline; the predeclared 4-seed ensemble
  is 4.58 pp.
- Synthetic images are a domain-randomisation prior, not real
  microstructure; synthetic accuracy itself is not evidence. Only
  held-out real-specimen error counts.
- Reference masks are approximate annotations, not physical truth.
- Cost is a dwell-based replay proxy, not instrument time or dose.
- µSAM EM weights are organelle-derived, not materials-specific.

## Data and citations

- Starter: https://github.com/DL4EM/michack3-reliable-sem
- Dataset (Zenodo, CC BY 4.0): https://zenodo.org/records/21931379 —
  Bachmann, Stiefel, Müller & Mücklich, DOI 10.5281/zenodo.21931379.
  Data are not redistributed here; fetch via the classical code.
- µSAM: Archit et al., *Segment Anything for Microscopy*, Nature
  Methods 2025; SAM: Kirillov et al. 2023. Pretrained weights are
  downloaded by the notebook, not redistributed here.
- Code was developed with AI assistance; methods, numbers and caveats
  are stated openly above. The hackathon AI-disclosure rule is still
  to be confirmed; we disclose straightforwardly.
