# Written protocol (preregistration): audit of N1 (Fable's two-mode rule) on ALL the BSE images (17 Dec ~02:30, written BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.
**Origin:** agent Fable (raiz_fable) proposed N1 (`candidates/raiz_n1_fable.py`, unchanged copy): Gaussian smoothing sigma 4 px, threshold at the midpoint between the two gray modes of the image itself, objects < 1000 px removed; if there are not two modes it uses the mean of the training specimens. Internal bench reproduced by me: 4.85 pp (AsCast 4.18 / 0h 6.73 / 9h 3.65) [C]. Limitation declared by Fable: it was designed after seeing the 12 images with their mask (there is no independent image).
**Hypothesis:** if N1 captures something real (two gray phases) and not a fit to 12 images, it must keep giving low error on the other ~277 BSE images per specimen (other kV, magnifications, microscopes, dwell) of the SAME 12 fields. (It is not an independent test of fields; it is one of imaging conditions.)
**Configuration:** N1 with constants untouched; polarity (carbide darker) and fallback mean taken from the 2 training specimens, as in the bench; images = `datos_extra` BSE detector, crop 1024, as in `robustness.py`. Without adjusting anything.
**Success:** MAE per held-out specimen <= 8 pp in all three (frozen B gave 12.1 / 11.5 / 12.7 on the same images). I also report: per kV, fallback rate (without two modes), signed bias.
**Refutes:** any specimen > 12 pp (ties with or loses to B) or fallback rate > 25 %.
**Does not do:** it does not use the held-out evaluation (the one with 12 external regions), does not adjust constants, does not choose among candidates. Any use of N1 on the held-out evaluation requires explicit authorization from the team lead and is declared post-hoc.

## RESULT (17 Dec ~02:33; run once, 277 BSE images of the same 12 fields, `robustness_n1.py`, `results/robustez_n1/filas.csv`)
**Correction:** above I cited "B gave 12.1/11.5/12.7" as figures per specimen; they are figures PER kV (5/10/20). Per specimen B gives 14.50 / 6.45 / 15.42 (mean 12.13) on those same images.
| | AsCast | Q980_0h | Q980_9h | mean |
|---|---|---|---|---|
| N1 (all the images) | 10.69 | 10.19 | 8.51 | **9.80** |
| N1 without those that fall to fallback | 8.80 | 10.47 | 6.08 | 8.45 |
| Frozen B | 14.50 | 6.45 | 15.42 | 12.13 |
Fallback rate (without two modes): 13 % / 27 % / 20 % (total 20 %). Per kV: N1 5 kV 17.77 · 10 kV 6.47 · 20 kV 5.46; B 12.14 · 11.46 · 12.73. N1 better than B on 62 % of the 277 images. Signed bias N1: +1.6 / +4.7 / +2.0.
**Verdict according to the rule written beforehand:** the success criterion (<= 8 pp in each specimen) is NOT met (10.7 / 10.2 / 8.5). The hard refutation is not met either (no specimen > 12 pp), but the fallback rate of Q980_0h (27 %) exceeds 25 %. Honest reading [C for the numbers, E for the interpretation]: N1 is NOT confirmed at the level we required; it does improve on B on average (9.8 versus 12.1) and clearly so at 10 and 20 kV (6.5 and 5.5 versus 11.5 and 12.7), but it fails at 5 kV (17.8; low contrast, 28-59 % of fallbacks) and worsens Q980_0h (10.2 versus 6.45). The fallbacks do mark where it fails (a warning, not a silent error) except for Fable's three-level case. It is not independent (same 12 fields).
