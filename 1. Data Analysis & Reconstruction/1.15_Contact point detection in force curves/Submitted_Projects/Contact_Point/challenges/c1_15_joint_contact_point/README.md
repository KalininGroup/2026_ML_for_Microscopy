# 1.15 Contact point in force curves: two methods made into one

> **In one sentence:** **on Nanosurf's real 18 kHz curves the baseline network (our colleague's) repeats better than ours at equal refusal, 0.43 against 0.58 nm, and the soft areas at 18 kHz remain unsolved** (our joint network refuses 60 % of the curves, the baseline 39 %). On simulated curves with known contact our network is first in two tests, one of them by a separate tester (median error 0.2-0.6 nm, about half that of the best rival or less). **How accurate either is on real curves is unknown: there is no reference for the true contact, and the simulated nm do not carry over to the real maps.**

We suggest the joint network for the slow lever and for 10 kHz, and the colleague's network at 18 kHz.

| | |
|---|---|
| Status | partly solved |
| Data | real, true contact unknown: one map of a PS-LDPE blend (slow lever), two of an SBS-PS blend (Nanosurf's probe WM0.8PTD, 10 and 18 kHz). Simulated, contact known |
| Please check first | soft areas at 18 kHz: is the gentle force before the steep rise already contact, or a sticky neck? |

![Real curves, errors in simulation, scatter and refusals on real maps](joint_contact.png)

*Data: Nanosurf. Top: the most typical soft curve of each real map. Bottom: where the truth is known the joint network wins; on real curves it is level with the colleague's at 10 kHz, behind at 18 kHz.*

## The problem
The contact point sets zero indentation: found 1 nm late at 10 nm depth, it makes a soft sample look 17 % stiffer. In air the tip **jumps** to the surface, which gives two points. **First touch**, when the gap closes on the approach, is our contact point, because indentation and modulus are counted from it (a microscopist of the team agreed). The **minimum** of the dip is the end of the jump, when the tip is already inside a soft sample; we report it beside the first.

## What we did
1. **The colleague's method**: three neural networks, trained only on simulated curves of eight contact laws, give a probability for every position. The joint network keeps this idea and design.
2. **New training curves:** a cantilever with two bending modes, the free waves and noise of these real files, signals as small as those of WM0.8PTD, soft layers, relaxation, sticky necks. What it cannot explain on real curves is added as a disturbance; those pixels are left out of the results.
3. **Refusal** by his rule: at most 5 % of the kept training-like curves wrong by more than 3 samples (612 per period).

Method, limits and rivals were fixed before the two tests; each ran once.

## Results on the real maps
The surface does not move between two scans, so topography plus contact height must come out the same. *Scatter* is its median change, per scan. It does not see a constant error.

| Same share kept by both | Joint | Colleague's |
|---|---|---|
| Slow lever, all curves: soft / stiff areas | **1.83** / 1.12 nm | 2.16 / **1.00** nm |
| 10 kHz, surest 60 % | 0.65 nm | 0.64 nm |
| 18 kHz, surest 60 % | 0.58 nm | **0.43 nm** |
| 18 kHz, surest 40 % | 0.48 nm | **0.40 nm** |
| Refused by its own rule: slow / 10 / 18 kHz | 0 / 4 / 60 % | 0 / 5 / 39 % |

At 18 kHz, 442 stiff curves are kept only by him: they scatter by 0.28 nm with his network, 0.59 with ours.

**A simple mark repeats better on the soft areas of WM0.8PTD:** the lowest deflection follows the changes of height best (correlation -0.68 and -0.66 at 10 and 18 kHz, -1 is perfect; joint -0.60 and -0.44, colleague's -0.57 and -0.47). But it marks the end of the jump, not first touch.

## Results in simulation
Distance from the true first touch in nm, median / 90 %; lower is better.

| Method | Slow lever | 10 kHz | 18 kHz | Tester's curves |
|---|---|---|---|---|
| **Joint network** | **0.61 / 2.3** | **0.32 / 1.4** | **0.16 / 0.9** | **0.18 / 0.7** |
| Colleague's, turning point given | 1.23 / 3.3 | 0.55 / 1.8 | 0.30 / 1.0 | 0.54 / 3.5 |
| Colleague's, his own preparation | 1.66 / 4.2 | 0.68 / 2.1 | 0.31 / 1.1 | 1.07 / 4.4 |
| [Our older fit](../c1_15_contact_point/README.md) | 2.16 / 7.2 | 0.83 / 12.5 | 0.42 / 3.1 | 0.87 / 10 |
| Best simple mark | 2.66 / 17 | 1.27 / 5.6 | 0.86 / 6.0 | 1.52 / 22 |

First three columns: 17,245 curves with contact laws in no training (JKR, liquid bridge, thin film). Last: 6,000 curves by a tester with his own code.  **On the colleague's own simulator he wins:** 0.5 / 2.9 against our 0.9 / 5.2 nm.

The usual rivals were run: a Hertz fit with free contact point (one of the simple marks) and the ratio of variances ([Gavara 2016](https://doi.org/10.1038/srep21267)), which errs by 2.46, 1.24, 1.14 and 0.91 nm (medians, columns as above) and follows the real soft heights less well than either network (correlation -0.50, -0.48, -0.12 at slow, 10, 18 kHz). More in the [notes](NOTES.md).

## Why we believe it, and how far
- Three other trainings give the same simulated errors.
- The two tests share the main physics of our training, in separate code. The tester had read part of our training simulator, and a classifier tells his curves from real ones.
- Our training saw the noise and free waves of these maps, the colleague's did not, and 10 kHz lies outside his training range. Part of our lead in simulation comes from this.

## Limits and open doubts
- **Why are 60 % refused?** In simulation it is 0-1 %: our simulators do not reproduce the real 18 kHz curves, and we do not know why. An extra test made afterwards used 300 soft curves with the real size of jump and ringing, pressed deeper (median 15.5 nm, only 17 above 20): 0 % refused, against 80 % of the real soft ones. So depth, as far as tested, does not explain it. The real jump is about three times wider than in that set.
- **The gentle force at 18 kHz.** A microscopist of the team thinks it is most likely a sticky neck (an assumption). Our simulator reads it as contact that began earlier: without that it leaves 29 instead of 22 % of the signal unexplained, but a freer fit can hardly do worse. The wide jump could fit with a neck; that is an observation, not an explanation. Neither is proven, and first touch moves by about 37 samples, 11 nm. A slow curve on the same spot would tell.
- **Which contact point is the right one?** It depends on the model, and either is fine if it is stated (confirmed by Nanosurf). Their paper fits a contact law on the way back; we mark first touch on the approach. Depths from the two are therefore not comparable.
- **No modulus is claimed.** In simulation our contact error alone changes it by 2-11 %, depending on the contact law.
- **Does the surface rise towards the tip before touch?** No simulator here has that.
- A soft sample of known modulus, with a known tip, would settle most of this.

## How to run it
From the repository root (Python 3.12). **A Nanosurf file**, about 20 seconds on a CPU for 48 x 48 pixels:
```
cd challenges/c1_15_joint_contact_point && pip install -r requirements.txt
python predict.py --curves MAP.nhf --out map.npz
```
It writes first touch, lowest point of the dip, expected error, refused or not, and depth after first touch for each pixel, and the picture `map.png`. `--grid 0` takes every pixel. On the three real maps it gives back the answers of the tables above (largest difference 0.15 of 612 samples, the same curves refused). The [one-command report](../c1_13_15_wavemode_report/README.md) uses the same network and adds stiffness, adhesion and regions.

**Does it work here?** 300 simulated curves with a known contact:
```
python example.py make in.npz
python predict.py --method joint --curves in.npz --out out.npz
python example.py check in.npz out.npz
```
It prints the median error on 300 simulated curves, 0.52 nm. Format for curves from other instruments: top of `predict.py`. A map of 512 x 512 takes over an hour without a graphics card. Other methods, real maps, training: [NOTES.md](NOTES.md).

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
Method, network design and first simulator: our colleague (MIT licence). [Gavara 2016](https://doi.org/10.1038/srep21267); Morozov [2024](https://doi.org/10.17072/1994-3598-2024-3-67-74), [2026](https://doi.org/10.21122/2220-9506-2026-17-1-77-86); [Gunstheimer 2025](https://doi.org/10.1002/smll.202507640). Data: Héctor Corte-León and Hans Gunstheimer (Nanosurf). Figures made from these data are shown with permission of Nanosurf; the data files are not included here and come from the challenge page.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
