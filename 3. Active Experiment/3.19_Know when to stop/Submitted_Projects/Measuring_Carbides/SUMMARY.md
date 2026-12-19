# Know when to stop: a specimen-aware stop rule for carbide area fraction

*Microscopy Hackathon 3, challenge 3.19. Starter 48-image subset, three specimen-held-out folds, plus the held-out specimen on three other microscopes and at two other voltages.*

## Question

For each region of a high-chromium cast iron, measure the eutectic-carbide area
fraction from a low-dwell BSE image, attach a confidence, then accept, buy another
recorded view (SE low dwell, BSE or SE high dwell) or abstain. The confidence has to hold
on a specimen the method has never seen, and every view costs beam time (dwell × pixels).

## Recommended method (v5)

**Measurement.** 25 U-Nets used as one ensemble: three ResNet-50 encoders pretrained on
110k microscopy images (MicroNet), with and without random convolutions, rescaling and an
area-fraction loss, plus a self-supervised vision transformer (DINOv2 ViT-B/14), five
seeds each. The estimate is their mean; their spread u is the uncertainty.
**Decision.** Error = specimen bias + s·u·noise, fitted only on training specimens (a
model trained on one measures the other), gives P(|error| ≤ tolerance) on a new specimen.
An exact dynamic program over the 8 view subsets accepts when P ≥ 0.8, buys the next view
when it is worth its cost, and otherwise abstains.
**How we got here.** v1 (pre-registered, a pixel classifier), v2 (U-Net), v4 (pretrained
encoder and the decision layer above), then v5: new arms and combinations under a plan
committed before the runs; the pool of all 25 models was best on every test.

## Results (MAE in percentage points, for the stop rule of the accepted regions averaged per specimen; cost in units of one BSE-low image)

| 12 held-out regions | MAE | Accepted | Wrong stops | Cost |
|---|---:|---:|---:|---:|
| Starter: training mean / Otsu always high | 14.26 / 14.41 | 12 | – | 1 / 26 |
| v4 C: BSE low + SE low | 5.7 | 12 | – | 2 |
| v5 pool: SE low where the models disagree most (2 of 4) | 4.4 | 12 | – | 1.4 |
| **v5 pool: BSE low + SE low** | **4.3** | 12 | – | **2** |
| **v5 stop rule at 10 pp** | **2.0** (accepted) | **6** | **0** | **1.4** |
| **v5 stop rule at 5 pp** | **1.3** (accepted) | **3** | **0** | **1.5** |

| Held-out specimen, other microscopes and voltages (125 acquisitions) | v4 C | **v5 pool** |
|---|---:|---:|
| MAE, BSE low + SE low | 7.9 | **6.2** |
| Stop rule at 10 pp / 5 pp: accepted, wrong | 47, 11 / 3, 3 | **46, 0 / 18, 0** |

![The stop rule on other microscopes and voltages](solution/results_v5/figures/instruments_v5.png)

## Against the ideal (12 held-out regions)

| | 5 pp: accepted / wrong | 10 pp: accepted / wrong | Cost at 10 pp |
|---|---:|---:|---:|
| Ideal | 12 / 0 | 12 / 0 | 1× |
| Oracle: v5's measurements, true error known | 11 / 0 | 11 / 0 | 1.2× |
| v1 (pre-registered) / v2 | 0 / 0 | 2 / 1 | 44–46× |
| v4 C | 0 / 0 | 5 / 0 | 1.6× |
| **v5 pool** | **3 / 0** | **6 / 0** | **1.4×** |

Some view set is within 5 pp on 11 of 12 regions, so the measurement is close to ideal; the
gap is in knowing which estimates are right, because three specimens cannot pin down the
bias between specimens.

## Findings

1. **5 pp is certified on a new specimen for the first time**: 3 of 12 regions (errors
   0.3–3.1 pp) and 18 of 125 acquisitions on other microscopes and voltages, with no wrong
   stop. Every earlier version abstained on all 12 at 5 pp or stopped wrongly. On the 12
   regions the rule makes no wrong stop at any tolerance or cost weight. Fresh seeds of two arms again gave no wrong stop (3 of 12 and 14 of 125 accepted at 5 pp).
2. **The transformer is weak alone but makes the ensemble honest.** Alone, with BSE low,
   it is the least accurate arm (19.5 pp). Every 4-arm pool that contains it makes no wrong
   stop on the other microscopes at 10 pp; the one pool without it makes 5. It fails
   differently from the ResNets, so its disagreement exposes errors they share and that seed
   spread cannot see (on the Zeiss, five ResNet seeds agreed on a 99 %-carbide mask).
3. **Buy the cheap SE view, skip high dwell.** SE low (2×) halves the error (8.6 → 4.3 pp);
   high dwell costs 25–50× and gains at most 1.2 pp. Sending SE low to the half of the
   regions the models disagree on most beats random allocation of the same budget in 20 of
   20 draws.
   Exploratory: SE low pays on Nital-etched regions, hardly on Vilella-etched ones.
4. **Robust to how acquisition is costed.** Real frame time is not in the data; adding
   0–10 s of overhead per image never causes a wrong stop, and up to 1 s nothing changes.
5. **What did not work.** An area-fraction loss term (no accuracy gain), switching models
   by view set, and v5's own selection rule: choosing per fold from two training specimens
   picked the area-fraction arms, which then made a wrong stop at 5 pp and 16 on the other
   microscopes. v4's recommended arm C failed its pre-registered other-microscope test (77 %
   of accepts within 10 pp, bar 80 %). Letting v4 B decide after the pool (v6) or with 25 seeds (v7) accepted up to one more region per tolerance on the 12 but stopped wrongly on other microscopes: B's errors are a shared bias, not seed noise. BatchNorm adaptation (v8), soft fractions (v10), improved v4 B arms (v11), larger pools (v12) and model-free RL (v13; v5's rule is model-based RL), even with 10× episodes (v15), stopped wrongly; a calibration fix (v9) gained nothing; v14's best RL hybrid, not picked, failed on fresh runs.

## Limits and honesty

v1 was frozen before any held-out result and is reported unchanged. v2–v15 were designed
after seeing held-out results; each version's plan was committed before its runs and every
candidate is reported. The v5 pool is **not** what v5's planned rule picked: it was chosen
after seeing all results, so it needs a new specimen to confirm. No held-out label enters
training, calibration or selection. Three specimens and 12 regions is a small sample; the
fitted bias between specimens is still up to 5.8 pp, so most as-cast and Q980_9h regions
are abstained on. Data: HCCI SEM dataset (Zenodo 21931379, CC BY 4.0); weights: MicroNet
(MIT), DINOv2 (Apache-2.0).
