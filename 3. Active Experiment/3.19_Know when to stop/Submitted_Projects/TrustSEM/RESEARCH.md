# RESEARCH — the full research trail of TrustSEM (challenge 3.19, "Know when to stop")
> Short version: **README.md** and the 2-page summary. This file keeps the whole trail — positive, negative and discarded results — so anything we claim can be traced to a script, a CSV and a written rule. The team worked in Spanish: the notes in `benchmark/` are English translations of the originals (kept in the git history) and `archive/` is kept as written. All figures below come from [`submission/FROZEN_NUMBERS.md`](submission/FROZEN_NUMBERS.md). **The final held-out run was used once, on the 16th, and was not run again** (every later check used the internal bench or other conditions of the same fields, and is labelled exploratory).

## 1. Question and evidence levels
We estimate the eutectic-carbide area fraction in high-Cr cast-iron SEM images and ask when a ≈25× costlier view (20–33× by region), or abstention, is worth it. Only 3 specimens and 12 fields exist, so: **[C] confirmatory** = held-out run (3-fold by specimen, once, not independent because development had rotated all three specimens); **[E] exploratory** = internal bench (train on one specimen, test on two; 24 rows = 12 images twice), 277 BSE images of the same 12 fields (136 low/high-dwell pairs), or 114 tiles outside the central crop; **[R] refuted** by its own written rule.

## 2. The tree (status of every line of work)
```mermaid
flowchart LR
  R["Measure the carbide fraction and know when not to trust it"]
  R --> A["A. Measure"]
  R --> B["B. Decide: accept, buy another view, abstain"]
  R --> P["C. Imaging physics"]
  A --> A1["Threshold, Otsu: 15.7 held-out"]
  A --> A2["Pixel forest B: 11.82 held-out [C] DELIVERED"]
  A --> A3["Stronger features, more data, histogram regression, priors: worse"]
  A --> A4["Frozen MicroNet 19.7, small U-Net 12.95 unstable, object filter O1"]
  A --> N1["N1 two-mode grey rule, no trained classifier: 4.85 internal, 9.80 on 277, 7.79 on tiles vs forest 15.31, fails at 5 kV [E]"]
  A --> NN["Fine-tuned MicroNet U-Net: 8.12 internal [E]"]
  A --> N6["N6c phase-anchored forest: 10.59 internal, 12.92 on 277 [R]"]
  B --> B1["Forest ambiguity, perturbations, view/model disagreement, image statistics: none ordered the error [R]"]
  B --> B2["Tree dispersion: 3 of 4 seeds, not confirmed on 24 new images p=0.53 [R]"]
  B --> B3["Three-decision policy: no edge over random, p=0.67; official macro 13.46 [E]"]
  B --> B4["Disagreement B vs N1 (I1) and interval of +-3 px (I2) [R]"]
  B --> B5["Object entropy of the U-Net (D1): p=0.058 on new images, inconclusive"]
  B --> B6["Ceiling for buying the second view: 1.0 to 1.3 pp [E]"]
  P --> P1["Voltage: BSE error falls from 5 to 20 kV for a threshold, not for the forest [E]"]
  P --> P2["N1 estimate falls 4.4 pp from 10 to 20 kV [E]"]
  classDef head fill:#171717,stroke:#171717,color:#ffffff,font-weight:bold;
  classDef ok fill:#dfe9df,stroke:#2f5d2f,color:#171717;
  classDef bad fill:#f4d9d3,stroke:#A33D2D,color:#171717;
  classDef open fill:#f2f2f2,stroke:#737373,color:#171717;
  class R,A,B,P head;
  class A2,N1,NN,B6,P1,P2 ok;
  class A3,A4,N6,B1,B2,B4 bad;
  class A1,B3,B5 open;
```

Colours: green = kept as a result (confirmatory or exploratory), red = worse or refuted, grey = control or inconclusive. Every box has dark text on a light fill, so it reads the same in GitHub's light and dark themes.

## 3. Chronology
| When (Bolivia) | What happened | Where |
|---|---|---|
| 14–15 Dec | Challenge released; team of three; starter, data and official rules read; 5 controls reproduced (Otsu, constant…) | `archive/docs/reto.md`, `benchmark/CHALLENGE-3.19.md` |
| 15–16 Dec | Forest **B** and the internal bench; one written rule per idea ("preregistration"); more than 45 stop signals tried by then (over 50 by the end) | `benchmark/TREE.md`, `PROTOCOL-*.md` |
| 16 Dec evening | **Held-out run, once**: B 11.82 vs constant 14.26; expensive view 11.13 (≈25× the cost) | `HELD-OUT-RESULTS.md`, `results/externo_*` |
| 16 Dec | Exploratory physics (voltage, detector); MicroNet; object filter O1; small U-Net | `PROTOCOL-MICRONET.md`, `-OBJECTS.md`, `-UNET.md` |
| 17 Dec, early | Four independent AI agents in isolated copies (Fable, MiMo, DeepSeek, Sonnet+Fable): **N1**, **N6c**, **D1**, fine-tuned U-Net | `archive/agent-reports/agentes-17dic/` |
| 17 Dec, morning | Our audit: reproduced N1, N6c, the U-Net and D1; I1, I2 refuted; ceiling of the second view; flag | `benchmark/PROTOCOL-AUTONOMY.md` |
| 17 Dec, midday | Three further reviewers (GPT 6.3 astra, Fable, DeepSeek); two last preregistered checks (E1 refuted, E2 partial); research frozen | `archive/agent-reports/agentes-17dic-revision/` |
| 17 Dec, afternoon | An outside reviewer's issue (#1) verified and its corrections applied | `submission/FROZEN_NUMBERS.md` |
| 17 Dec, 15:50 | Last check, protocol written first, run once: delivered forest against N1 on the 114 unseen tiles (15.31 vs 7.79 pp; training mean 17.84). Exploratory; the delivered method does not change. Research frozen | `benchmark/PROTOCOL-AUTONOMY.md` (section "RESULTADO B"), `results/campana_final/e2_b_vs_n1.csv` |

## 4. Hypotheses, results and decisions (the ones that changed the story)
| Idea | Result | Verdict | Source |
|---|---|---|---|
| Forest B on 14 rank-normalised features | held-out 11.82 vs 14.26; follows the training specimen's level (spread 0.2 internal, 0.51 held-out); a constant between 23.5 and 40 % ties it | [C] delivered, weak transfer | `PROTOCOL-CONFIRMATION.md` |
| Shape-aware fixes (O1 object filter, U-Net) | helped the heat-treated (Q980) specimens, hurt AsCast | [E] mixed; one reading (not tested) is that it follows the sign of B's bias in each specimen | `PROTOCOL-OBJECTS.md`, `-UNET.md` |
| N1: threshold at the midpoint of the two grey modes | 4.85 internal (4.20 without 2 fallback rows); 9.80 vs B 12.13 on 277; 7.79 vs 17.84 (constant) on tiles; 17.8 at 5 kV | [E] promising | `PROTOCOL-N1-CONFIRMATION.md` |
| N6c, phase-anchored forest | 10.59 internal, 12.92 on 277 | [R] copies training level again | `agentes-17dic/RESULTADO_mimo.md` |
| Fine-tuned MicroNet U-Net | 8.12 (3 seeds), AsCast Nital −45 pp every seed | [E] promising, internal only | `agentes-17dic/RESULTADO_sonnet_fable.md` |
| Stop signals (>50) | none confirmed on new images; the two best failed | [R] | `PROTOCOL-DISPERSION.md`, `-RISK.md` |
| I1, I2, D1 | p=0.935 / coverage 26 % / p=0.058 | [R] / [R] / inconclusive | `PROTOCOL-AUTONOMY.md` |
| Second view (BSE low→high) | ceiling 1.30 internal, 1.03 (B), 1.33 (N1) pp; high dwell worse on average | [E] bounded benefit | `autonomy_hc_ha.py` |
| Retrospective oracles, 136 pairs (within 5 pp) | B cheap 29, N1 cheap 59, N1 choosing the view 69, choosing B or N1 on the cheap view 76, everything 90 | [E] headroom, not a policy | `archive/agent-reports/agentes-17dic-revision/` |
| E1 secondary carbides; E2 unseen tiles | refuted / partial (macro 7.79; AsCast 12.37) | [R] / [E] | `PROTOCOL-AUTONOMY.md` |
| Forest B against N1 on the 114 unseen tiles (protocol written first, run once) | B 15.31, N1 7.79, training mean 17.84 (AsCast 16.17 / 12.37 / 18.31; Q980 0h 17.22 / 7.64 / 19.14; Q980 9h 12.54 / 3.35 / 16.07); N1 lower in 3 of 3 specimens and 11 of 11 fields; no p-values | [E] same 12 fields, tiles not independent; B stays the delivered method | `PROTOCOL-AUTONOMY.md`, `b_vs_n1_tiles.py` |

## 5. What we decided, and why
1. **Deliver B** as the measurement (`fraction`); `accept` is always true and `risk` is the forest ambiguity, **not validated as confidence**. N1 is reported as an exploratory finding, not as the delivered method.
2. **Do not spend the held-out run again.** N1 fits no classifier (it takes only the polarity and a fallback mean from the training specimens), and the 12 regions were used to design it; re-running would return ≈ its internal number by construction.
3. **Close the research** after the last preregistered checks; count every attempt (more than 50 stop signals, 4 agents' nodes, 85+ logged bench runs before 17 Dec).
4. Report negative results with their p-values; call anything seen before it was tested exploratory, even when a rule was written first.

## 6. Limitations
3 specimens and 12 fields; the 277 images and 114 tiles are not independent samples. N1 was designed while looking at the 12 images and fails at 5 kV; its fallback is a training mean, not a calibrated warning. The official crop over-represents carbide in AsCast (45.4 % vs 32.4 % full field); pixel size differs 5× between Overview (≈74 nm) and Detail (≈13.5 nm), so pixel filters are not physically equal; N1's estimate itself depends on voltage. Most written rules entered git together with their results, so only the held-out rule is verifiably prior. Costs: the starter charges the cheap view too (10.91 M vs 10.49 M for the expensive view alone; ≈25×, 20–33× by region).

## 7. Audits and reviews (who checked what)
| Check | What it covered | Outcome |
|---|---|---|
| Our audit of the four agents (17 Dec, morning) | Reproduced by us: N1 (4.85 internal), N6c (10.59 internal, then 12.92 on 277 images), the fine-tuned U-Net (3 own seeds, mean 8.12), and the test of D1 on 24 new images (p = 0.058) | N1 kept as exploratory finding; N6c refuted; U-Net internal only; D1 inconclusive |
| **Not reproduced by us** (agent reports only) | N4 (phase-anchored forest, reported 5.12), robustness of N1 to 8 constants, D2 / D2d / D3 / D4, the random-weights control N2 (reported 9.96), test-time augmentation | Listed in `MATRIZ_I3.md`; none is used as evidence in the summary |
| **Never run or unfinished** | U-Net on the 277 images; a DINOv2 comparison (cut after 20 min, no result) | Closed for time; reserved for after the hackathon |
| Three independent reviewers (GPT 6.3 astra, Fable, DeepSeek; 17 Dec, midday) and a deliberation | Statistics, physics and decision theory of the autonomy claims; which pending checks were worth running | Only one more check was run: forest against N1 on the unseen tiles (section 4) |
| Outside reviewer, issue #1 | Eight text corrections (medians vs means, images per specimen, cost of the expensive view) | All verified and applied |
| Documentation round (17 Dec, afternoon) | Numbers of the PDF, README and this file against the frozen table (DeepSeek); wording, physics and presentation (Fable in a separate session); an external reading of the PDF | Corrections applied; e.g. N1 is no longer called "untrained" (it takes the polarity and a fallback mean from training), and a rule about the sign of the gain was removed for lack of support |

## 8. Learning material kept in the repository
The team was new to both machine learning and microscopy, and the repository keeps the material written to learn along the way (in Spanish): `archive/docs/como-funciona.md` (how the system works, without assuming ML), `archive/docs/reto.md` (the challenge rules), `archive/docs/experimentos.md` (what was tried), `archive/team/` (step-by-step task sheets for each member), `archive/contributions/` (each member's work and notes) and `archive/ai-council/` (the councils of AI advisers and their verdicts).

## 9. Where to look
Per-idea rules and outcomes: `benchmark/PROTOCOL-*.md` · tree of the internal bench: `benchmark/TREE.md` · findings: `benchmark/FINDINGS.md` · independent agents and the audit: `archive/agent-reports/agentes-17dic/` (reports, `MATRIZ_I3.md`) and `…/agentes-17dic-revision/` (three reviewers + our audit) · scripts: `benchmark/*.py` · results: `benchmark/results/` · frozen numbers: `submission/FROZEN_NUMBERS.md`.
Data: HCCI SEM dataset (Zenodo 10.5281/zenodo.21931379, CC BY 4.0). Starter code: MIT. Pre-trained MicroNet weights (NASA; MIT-licensed, downloaded separately, not redistributed here). AI assistants are declared in the README.
