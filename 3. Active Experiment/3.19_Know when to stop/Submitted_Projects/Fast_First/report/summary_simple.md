# Fast first, slow if unsure: knowing when a fast SEM photo is good enough

**Microscopy Hackathon 3, Problem 3.19 ("Know when to stop")** · Alexander Granlund, Bogdan Olsson · Chalmers University of Technology (student team)
**Code:** https://github.com/Alexander-Granlund/michack3-reliable-sem · **Video:** https://www.youtube.com/watch?v=jisyZ7J47xI

<!-- Simple version, written step by step with Alexander (Dec 16). Target: about 1,000 words + 1 table + 1 figure = 2 pages.
     Tested layout that fits 2 A4 pages: margins 0.7 inch (1.8 cm), Arial 10 pt, figure 4.2 inches (10.7 cm) wide.
     Numbers come from figures/results_table.md. -->

## Abstract

We measure how much of each SEM photo of high-chromium cast iron is carbide (the carbide area fraction). For each region we also decide if the fast, noisy photo is good enough, or if a slow, clean photo is worth buying. On the fast photo we use darkness: we blur the photo strongly, the computer picks a cut-off for each photo, and darker pixels count as carbide. This is 9.95 percentage points off on average, against 14.26 for just guessing the average of the training specimens. On the slow photo we add a second clue, smoothness, and the error falls to 4.52 points. Two warning lights, computed from the fast photo alone, tell us which slow photos to buy. We always test on a specimen the method has never seen. With one slow photo per specimen (3 of 12), the error is 5.29 points, while random picks give 8.59 on average. This takes 28% of the beam time of buying every slow photo.

## 1. Problem and data

We use the challenge subset of the HCCI dataset (Bachmann et al.): 12 regions from 3 specimens (AsCast, Q980_0h_WC, Q980_9h_AC). Each specimen has 4 regions: two zoom levels times two etchings (Nital, Vilella). Each region is photographed four ways: SE or BSE detector, fast (0.3 or 0.5 µs per pixel) or slow (10 µs). One reference mask per region marks the eutectic (large) carbide; it was made by a segmentation program, then corrected by an expert.

In BSE photos, carbide is darker than the surrounding metal in all 12 regions. It contains light carbon atoms, which lowers the average atomic number, and lighter atoms bounce back fewer electrons (Goldstein et al., 2018). But the gray level shifts from specimen to specimen, so one fixed cut-off fails. The starter's two methods lose to guessing the training average (Otsu 15.67 and fixed cut-off 20.06 vs 14.26 points).

The Nital and Vilella regions show the same six spots. So we always test on a whole held-out specimen, and tune the blur, the clue mix and the warning limits on the other two (the training specimens).

## 2. Method

*Fast measurement.* We blur the fast BSE photo strongly and let Otsu's method pick a cut-off for that photo alone.

*Slow measurement.* We add a second clue: carbide is smooth, while the metal is grainy. For every pixel we rank darkness and smoothness within the photo, mix the two ranks, and split the mix with Otsu. On fast photos the noise makes the carbide look grainy too: smoothness helps in two specimens but fails badly in the third. So the fast answer uses darkness only.

*Two warning lights,* computed from the fast photo alone. **Nudge:** move the cut-off a little (±0.04). If the carbide amount jumps, the split is shaky. The starter's quality gate uses the same ±0.04 idea, mixed with two other inputs. We use it alone, on the blurred photo. **Disagree:** measure the fast photo with and without smoothness, as a warning only. A big difference means one answer is wrong. The **worry score** is the larger of the two.

*Deciding.* **Worry order:** each specimen buys the slow photo for its 1, 2 or 3 most worrying regions. **Trust rule:** decide one region at a time, and buy the slow photo if nudge > N or disagree > D. N and D are chosen on training, where at most half of the regions may get the slow photo. The held-out specimens have no such limit: there the rule bought 7 of 12 slow photos (2, 1 and 4 of 4).

## 3. Results

In the table, errors (in points) are averaged within each held-out specimen, then over the three. "Random" buys the same number of slow photos per specimen but picks the regions blindly. A *wrong stop* is an answer more than 5 points off. *IoU* (0 to 1) says how well our carbide map overlaps the expert mask.

| Policy | Slow photos | Beam time (µs/pixel) | Mean error | Random picks | Wrong stops | IoU |
|---|---:|---:|---:|---:|---:|---:|
| Starter (Otsu), always fast | 0 / 12 | 0.40 | 15.67 | – | 75% | 0.48 |
| Ours, always fast | 0 / 12 | 0.40 | 9.95 | – | 58% | 0.70 |
| **Worry order, 1 per specimen** | **3 / 12** | **2.90** | **5.29** | **8.59** | **50%** | **0.74** |
| Worry order, 2 per specimen | 6 / 12 | 5.40 | 4.61 | 7.24 | 33% | 0.70 |
| Trust rule | 7 / 12 | 6.23 | 6.03 | 7.61 | 50% | 0.71 |
| Ours, always slow | 12 / 12 | 10.40 | 4.52 | – | 17% | 0.66 |

*The warning lights find the big mistakes.* Our two largest fast-photo errors were both ranked most worrying in their specimen. The slow photo, with the smoothness clue, cut them from 48.4 to 2.1 points and from 23.7 to 13.0. Of the 64 ways to pick one region per specimen, only 2 do better than ours. Per specimen, the worry order beats random in AsCast (4.74 against 13.49) and Q980_0h_WC (7.51 against 8.95). In Q980_9h_AC the fast photo is already good (3.38), and random is slightly better (3.34 against 3.63).

*Deciding one region at a time is harder.* The trust rule beats random on average (6.03 against 7.61), but 8 of the 24 possible random picks do better.

*The lights miss the medium mistakes.* With one slow photo per specimen, half of the answers are still wrong stops, about the same as for random picks (48%). For the trust rule, random does better here (38% against 50%).

![Figure 1](../figures/tradeoff.png)
*Figure 1. Mean error against beam time. Blue: ours. Orange: starter. Diamonds: average of all random picks. Shaded band: all possible random picks, from lowest to highest error.*

## 4. What did not work, and limits

*Blind spot: smooth austenite.* Austenite is another form of the metal. In AsCast it is smooth like carbide and fools the smoothness clue. In Q980_0h_WC it is fairly dark and mostly fools the darkness clue. Even with the slow photo, two answers are more than 10 points off (10.6 and 13.0). The first was only 0.1 points off with the fast photo: smoothness made the slow answer worse. In those two, 64.6% and 86.9% of the pixels we wrongly count as carbide are austenite.

*A fix we tested and left out.* We erased the pixels that are brightest in the SE photo from the carbide map. With slow photos everywhere, the error fell from 4.52 to 3.06 points. But with one training region removed, the gain was gone (4.89 against 4.51 without the fix). In two of three specimens, some SE photos put in the wrong place worked as well as the right one.

*No way to give up.* We tested two warning signs for a slow answer that is still wrong. Neither worked: the loudest warning was for an answer only 2.1 points off. So our method always gives a number, even a wrong one.

*Little data.* We have three specimens, one microscope and six spots etched twice. Differences of a few points can be luck. We also looked at numbers from all 12 regions while designing the method, so our results may be a little optimistic.

*What the numbers hide.* Mistakes can cancel. In one AsCast region we wrongly add 17.3% of the photo and miss 12.7%, yet land only 4.6 points off. Our cost counts only scan time, not total microscope time.

## Credits

Our code is a fork of the challenge starter DL4EM/michack3-reliable-sem (MIT). We reuse its data downloader, `normalize`, `otsu` and `summarize`. The photos and masks come from the HCCI dataset by Bachmann, Stiefel, Müller and Mücklich (Zenodo, DOI 10.5281/zenodo.21931379, CC BY 4.0). AI assistants (Claude, Gemini) helped write the code, figures and text. We wrote all our code during the hackathon (Dec 15–17, 2026).

**References.** Goldstein et al., *Scanning Electron Microscopy and X-Ray Microanalysis*, Springer, 2018. Otsu, IEEE Trans. Systems, Man, and Cybernetics 9(1), 62–66, 1979.
