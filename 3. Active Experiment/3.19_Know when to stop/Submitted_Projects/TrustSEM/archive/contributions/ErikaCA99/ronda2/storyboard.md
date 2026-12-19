# Storyboard — 2-minute video (challenge 3.19 "Know when to stop")

Central message: **when to trust a measurement, and when to abstain or ask for another image.** Numbers come from `submission/SUMMARY_EN.md` (held-out run, 12 regions, 3 specimens). Anything marked **[[FILL: ...]]** may change today: replace it with the final value before recording. Narration has about 290 words (about 145 words per minute). No fast animation over numbers; large figure text; carbide mask always shown as an outline.

| Time | What we see | What we say |
|---|---|---|
| 0:00–0:14 | Tile `fig_video_AsCast_Detail_Nital_bse_high`, then the same tile with the outline (`..._bse_high_outline`) fading in. Caption: "Cast iron, BSE image. Outline = expert carbide mask." | This is high-chromium cast iron under an electron microscope. The grey regions are hard carbides. We want the fraction of the image that is carbide, and we want to know when that number can be trusted. |
| 0:14–0:29 | Pair BSE low / BSE high of `Q980_9h_AC_Overview_Vilella` (tiles `_bse_low`, `_bse_high`), labels "cheap view" and "expensive view, about 25x cost". Small text: "12 regions, 3 specimens". | We have twelve regions from three specimens. Each has a cheap view and an expensive view that costs about twenty-five times more. For every region the system must accept its measurement, ask for another view, or flag the result. |
| 0:29–0:48 | `submission/fig1_error_cost_coverage.png`, panel A (error against cost), highlighting three points: training mean, cheap view, expensive view. Caption: "Train on 2 specimens, test on the 3rd; not independent of development." | Training on two specimens and testing on the third, the cheap view has an average error of **[[FILL: 11.8]]** percentage points. Guessing the training mean gives 14.3. The expensive view reaches **[[FILL: 11.1]]**, at twenty-five times the cost. The gain is small and the error is still large. |
| 0:48–1:07 | `fig_video_AsCast_Detail_Nital_bse_high_outline` on the left. On the right, large text: "true 62.0 %" and "predicted 27.6 %". Then the figure `archive/contributions/ErikaCA99/fig_que_falla.png`, panel (a), for a second. | Some answers are far off. In this region the true carbide fraction is sixty-two percent. The system predicts twenty-seven point six, and its risk score is not higher than the median. Nine of the twelve held-out answers miss by more than five points. |
| 1:07–1:27 | Two pairs side by side from `fig_examples_hits_misses_dwell` (crops): left Q980_9h_AC_Overview_Vilella "14.3 → 9.2 pp"; right AsCast_Overview_Nital "10.0 → 14.5 pp". Caption: "Expensive view: helps here, hurts there." | Does the expensive view help? Sometimes. In this Q980 region it cuts the error from fourteen point three to nine point two points. In this AsCast region it raises it from ten to fourteen point five. Over the twelve regions it helped in six and hurt in six. |
| 1:27–1:46 | Plain slide, one line each: "More than 45 stop signals tried", "None confirmed on 24 held-back images (same specimens, 5 and 20 kV)", **[[FILL: status of the stop rule, e.g. «decision rule: experimental, not validated»]]**. | Can the system know when to stop? We tried more than forty-five risk signals. The two that looked promising were not confirmed on held-back images of the same specimens. **[[FILL: final result of the decision rule, if it changes today.]]** |
| 1:46–2:00 | Montage of three tiles (AsCast, Q980_0h_WC, Q980_9h_AC, outline version). End card: "TrustSEM · github.com/IEQ369/TrustSEM · Data: HCCI SEM dataset, Zenodo 10.5281/zenodo.21931379, CC BY 4.0". | So when should you trust a measurement? Not because a score says so. **[[FILL: final conclusion, one sentence.]]** A real stop rule needs testing on new specimens. Until then, abstain or ask for another image. |

## Word count

Narration: 285 words in 120 s (about 2.4 words per second, 142 per minute), counted with each [[FILL]] value as written now. Words per shot: 36, 39, 46, 43, 48, 39, 34. If a [[FILL]] grows by more than a few words, shorten the line before it so the total stays near 290.

## Assets for each shot

| Shot | File | Where |
|---|---|---|
| 1 | `fig_video_AsCast_Detail_Nital_bse_high.png`, `..._bse_high_outline.png` | `figuras_listas/` |
| 2 | `fig_video_Q980_9h_AC_Overview_Vilella_bse_low.png`, `..._bse_high.png` | `figuras_listas/` |
| 3 | `fig1_error_cost_coverage.png` | `submission/` (team figure, panel A) |
| 4 | `fig_video_AsCast_Detail_Nital_bse_high_outline.png`; `fig_que_falla.png` | `figuras_listas/`; `archive/contributions/ErikaCA99/` |
| 5 | crops of `fig_examples_hits_misses_dwell.png` (rows 3 and 4) | `figuras_listas/` |
| 6 | text slide, no image | — |
| 7 | the three `*_bse_high_outline.png` tiles | `figuras_listas/` |

## Notes for the team

- Every figure number in this storyboard is copied from `submission/SUMMARY_EN.md` or from `externo_B_baja|alta/filas.csv`; none was recomputed.
- The base script `archive/contributions/coordinacion/borradores/GUION.md` is older: it says the external results are not run yet, and it quotes the internal figures 14.00 and 13.20. This storyboard follows `SUMMARY_EN.md` instead. See `NOTAS.md`.
- "About 25x cost" is the ratio of mean costs used in the summary. Per region the ratio is 33x (Nital) or 20x (Vilella).
