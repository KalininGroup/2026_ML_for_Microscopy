# Can an LLM agent design a better segmentation model? Agent-guided phase segmentation of DP800 steel

> **Draft for T14 (owner: Nick).** A proposal to edit, cut or replace. ⟦TO FILL⟧ marks numbers that do not exist yet (hub runs, test set). Every other number has its source in the notes at the end. Target: 2 pages as a Google Doc.

**Group 6, TU Wien (Microscopy Hackathon 3, challenge 1.21):** Daniel Petriceanu, David-Alexandru Donosa, Nichita Sorin Sacolic, Andrei Sticlaru · Code, weights, data scripts: github.com/andreisticlaru/microscopy-hackathon-3

## 1. Question and physics

DP800 is a dual-phase steel: islands of hard martensite in a soft ferrite matrix. The martensite area fraction, which equals the volume fraction on a random section, largely sets strength and formability, so it is the number a metallurgist reads from an SEM micrograph. We segment SEM images into ferrite and martensite and score both pixel overlap (martensite IoU) and the error of the martensite fraction per image, in percentage points (pp).

The challenge asks whether an LLM agent, given the same budget and rules as a researcher, can improve a segmentation model, and at what cost. We compare a fixed baseline (B0) with a single-LLM agent (B2) and an agent that picks an LLM per role (B3).

## 2. Data, and a leak we removed first

We use the open DP800 benchmark (Zenodo 11224127, CC BY 4.0): 171 SEM fields of 512 × 512 px with expert labels; 143 training, 20 validation, 7 test fields (one field unused). Martensite covers 28 % of the training pixels, and 7–64 % per field.

Before any experiment we audited the split for near-duplicates. Ten field pairs overlap, and two of them crossed training and validation. We rebuilt the split so each pair stays on one side (`split_v2`). The baseline moved from 0.800 to 0.803 IoU, within its seed noise: the leak was real but small. The 7 test fields were not used for any decision.

## 3. Method: three tracks, one set of rules

**B0** is a U-Net with an ImageNet ResNet-34 encoder (cross-entropy + Dice, flips, lr 3·10⁻⁴, 8 minutes of training). **B2** and **B3** start from B0 and run an agent loop: research (literature search and reading through one shared tool), propose one change with a hypothesis and verbatim quotes, an independent critic model checks the claims, train for 8 minutes, then keep or revert. B2 uses Claude Opus 5.5 for every role. B3 uses Opus to plan, Sonnet to read and critique, and Haiku to analyse.

The rules are the same for every track: 4 tries of 8 GPU minutes, a fixed menu of settings (architecture, encoder, loss, class weight, augmentation, crop, learning rate, post-processing), at most 4 literature calls per try, and the same split and scorer. A change is kept only if martensite IoU rises by at least 0.005, above B0's seed noise, with the fraction error at most 0.5 pp worse. Every try is logged with its hypothesis, sources, result and decision. A researcher-led track (B1) was planned but not run for lack of time.

## 4. Results (validation, 20 fields)

| | B0 | B2 (one LLM) | B3 (LLM per role) |
|---|---|---|---|
| Martensite IoU | 0.800 (3 seeds) | **0.823** | 0.815 |
| Ferrite IoU | 0.913 | 0.924 | 0.921 |
| Martensite fraction error, mean abs. | 1.61 pp | 1.52 pp | **1.14 pp** |
| Kept changes | – | stronger augmentation; lr 0.001 | U-Net++ |
| LLM calls / tokens in / out | – | 43 / 333 k / 21 k | 54 / 425 k / 33 k |
| LLM cost, 4 tries | – | 1.75 USD | **1.37 USD** |
| Test set (7 fields, scored once) | ⟦TO FILL⟧ | ⟦TO FILL⟧ | ⟦TO FILL⟧ |

These runs used a Colab L4 GPU. ⟦TO FILL: the official hub runs, if they finish.⟧ The GPU barely matters for B0: 0.803 ± 0.001 on a V100, 0.805 ± 0.001 on a T4 and 0.800 on the L4, with the same 8-minute budget.

Both agents beat the baseline. B2's gain (+0.023) is about four times B0's seed noise (±0.006), and a second, independent B2 run kept the same two changes (0.828). B3 gained less IoU but gave the best phase fraction, at 22 % lower cost despite 28 % more tokens, because cheap models did the reading. The keep rule also worked as intended: B2's fourth try scored 0.824 but was reverted, since 0.001 above the best kept try is within the noise.

## 5. What we learned about the agent

The first version read papers but cited none in its decisions (0 of 4 tries). The cause was our code: the revision step dropped the evidence. After requiring verbatim quotes, checking them against the paper text, and adding an independent critic, 6 of 12 tries cited a verified passage, some of which argued against the agent's own proposal. Literature access alone does not make a design literature-based; it has to be checked.

## 6. Where the models fail, and why: physics

**Phase boundaries.** 64 % of B0's wrong pixels lie within 2 px of a ferrite–martensite boundary, where the error rate is 29 % against 2.6 % inside grains; 86 of 213 small martensite islands are missed. In the SEM image the phase edge is a soft contrast gradient from the etched relief, and the labels are uncertain there. The agents improved large regions, not this limit.

**Robustness to the microscope.** We changed the validation images as an SEM session would and scored the B0 model against the unchanged labels. Contrast and brightness changes cost less than 0.03 IoU. Defocus and pixel size degrade gradually (about 0.01–0.02 IoU up to 2 px blur or ±25 % scale). Shot noise breaks the model: at a relative dose of 50 electrons per pixel IoU falls to 0.40, and the model calls almost everything ferrite (−16 pp), although a human still sees the islands. Martensite is recognised by fine surface texture, which noise destroys first. Practical consequence: record at a dose and pixel size close to the training data, or train with noise and scale augmentation, which our agents' menu lacked.

## 7. Limitations

No researcher track (B1). Changes were limited to a settings menu, although the challenge allows any architecture. One training run per try, with seed noise of ±0.006, so the B2–B3 gap (0.008) is not conclusive. The keep rule compared the first try with the stored B0 mean, not with B0 on the same GPU (differences ≤ 0.003). Quotes were checked for exact wording, not for relevance. The robustness study covers B0 only. ⟦TO FILL: hub outages forced runs on Colab; final test status.⟧

## 8. Reproducibility

Everything is open: data download and split scripts, training and scoring code, agent loop and logbooks, the B0 weights as a GitHub release, and a demo notebook that segments the sample images or your own on a CPU. ⟦TO FILL: release of the final model.⟧

---

### Sources of the numbers (remove before submitting)

- Data, split, leak: `scripts/standin_data/`, `data/splits/split_v2.json`, `results/README.md`. Class balance computed on the 143 training masks.
- B0 V100: `results/split_v2/b0_summary.json`. B0 T4: Daniel's hub run, 17 Dec 16:22 (0.8042 / 0.8052 / 0.8069), not yet in git.
- B0/B2/B3 on Colab, tokens, cost, tries, citations: `docs/review-17-dec/` (PR #51). The B0 column is from that table: IoU = mean of 3 seeds, the other rows are seed 0.
- Boundary and region errors: B0 V100 means in `results/README.md`.
- Robustness: `results/split_v2/robustness_b0.json`, `figures/robustness_b0.png` (PR #54).
