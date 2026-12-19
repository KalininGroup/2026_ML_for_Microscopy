# Video script: "Fast first, slow if unsure" (simple version)

Problem 3.19 "Know when to stop" · Alexander Granlund & Bogdan Olsson · Chalmers, Student team
About 310 spoken words, about 2:10 at a calm pace (limit: 3:00). Numbers come from `figures/results_table.md`.

---

## Scene 1: The question (0:00-0:20) · Bogdan
**On screen:** `figures/video_scene1.png`, full screen: title "Fast first, slow if unsure", the fast BSE photo ("fast 0.3 µs") next to the slow photo of the same spot ("slow 10 µs"), names, "Chalmers · Student team · Problem 3.19".

> "An electron microscope can photograph a spot fast or slow. The fast photo is cheap but noisy. The slow one is clean, but takes twenty times longer or more. Our question: can the computer tell when the fast photo is good enough?"

*Source:* fast scans 0.3 or 0.5 µs per pixel, slow scans 10 µs (10 ÷ 0.5 = 20, 10 ÷ 0.3 ≈ 33, so 20-33 times).

## Scene 2: Why it's hard (0:20-0:45) · Bogdan
**On screen:** three BSE photos side by side, one per sample (AsCast, Q980_0h_WC, Q980_9h_AC), carbide outlined. Big text: "Guess the average: 14.3 points off. Starter code: 15.7 and 20.1 points off." (`figures/video_scene2.png`)

> "We measure how much of each photo is carbide, hard grains in cast iron. Carbide looks darker in BSE photos, because its light carbon atoms bounce back fewer electrons. But how dark changes from sample to sample, so one fixed cut-off fails. Both starter methods did worse than just guessing the average."

*Numbers:* starter fixed cut-off 20.1, starter Otsu 15.7, guess the average 14.3 (`figures/results_table.md`, fast scan).

## Scene 3: How we measure (0:45-1:10) · Alexander
**On screen:** `figures/video_scene3.png`, full screen: one fast photo in 3 steps, "1 Fast photo" → "2 Blur it" → "3 Dark = carbide" (carbide coloured in blue). Below, two boxes: "Fast photo, darkness", "10 points off" and "Slow photo, darkness + smoothness", "4.5 points off".

> "We use two clues. Darkness: we blur the photo strongly and let the computer pick a cut-off for each photo. On the fast photo, that's 10 points off. Smoothness: carbide is smooth, metal is grainy. On the clean slow photo, both clues together reach 4.5 points. On the noisy fast photo, this clue is less reliable."

## Scene 4: Knowing when to worry (1:10-1:35) · Alexander
**On screen:** `figures/video_scene4.png`, full screen: AsCast_Detail_Nital. Left: the starter's answer on the fast photo, "51 points off", "its risk score: 0". Middle: our two warning lights (nudge calm = dark ring, disagree ALARM = orange) and "Buy the slow photo →". Right: our answer on the slow photo, "48 → 2 points off".

> "So when should we buy the slow photo? We use two warning lights, from the fast photo alone. One: nudge the cut-off. If the answer jumps, it's shaky. Two: compare both methods. If they disagree, something's wrong. Here, the starter code was 51 points off and said 'no risk'. Our disagree light caught it, and 48 points off became 2."

## Scene 5: Does it work? (1:35-1:55) · Bogdan
**On screen:** `figures/video_scene5.png`, full screen. Point at: our picks (5.3), the random diamond (8.6), always slow (4.5).

> "We tested fairly: tune on two samples, test on the third. Buying the slow photo only for the most worrying spot in each sample, three of twelve, cuts the error from 10 to 5.3 points. Always slow gives 4.5, with about three and a half times the beam time. Random picks give 8.6."

*Source:* worry order 1 per sample 5.29 pp at 2.90 µs/px; always slow 4.52 at 10.40 (10.40 ÷ 2.90 = 3.6 times); random same budget 8.59 on average (of all 64 possible random picks, only 2 are better than ours).

## Scene 6: Limits + thanks (1:55-2:15) · Alexander
**On screen:** `figures/video_scene6.png`, full screen. Left: the slow photo of Q980_0h_WC_Overview_Nital, with the pixels we wrongly count as carbide in orange and the real carbide outlined in green. Right: "Our limits" and 3 short bullets. Bottom: GitHub link, then two lines: "Starter code: DL4EM/michack3-reliable-sem (MIT)" and "HCCI dataset: Bachmann et al., Zenodo 10.5281/zenodo.21931379 (CC BY 4.0)".

> "Our limits: austenite, another form of the metal, is smooth like carbide and fools even the slow photo. A fix using the SE photo only truly helped one spot, so we left it out. With three samples, we're better on average, not always. Our code is on GitHub. Thanks to the starter code and the HCCI dataset by Bachmann and colleagues."

*Source:* Alexander decided on Dec 16 to keep the SE veto out of the method (DECISIONS.md, newest SE veto note).

---

## Questions a judge might ask (be ready)
- **What are "points off"?** Distance from the true carbide %: true 30%, we say 44% → 14 points off.
- **Why does guessing the average beat the starter?** True values are always 19-62%, so a middle guess is never terribly wrong; the starter is sometimes hugely wrong (51 points).
- **Why two warning lights?** They catch different mistakes (like a smoke detector and a CO detector). We use the bigger one as the worry score.
- **Is the nudge light your own idea?** Not entirely. The starter's quality gate uses the same ±0.04 nudge as one of its inputs. We do it on the blurred photo and use it directly as a warning. The disagree light is our addition, and it is the one that caught the 48-point miss.
- **Do the 5.3 points come from deciding one spot at a time?** No. We first look at the fast photos of all four spots of a sample, then pick the most worrying one. Our one-spot-at-a-time rule gives 6.0 points with 7 slow photos (random: 7.6).
- **Why is 3 slow photos per sample (4.81) worse than 2 (4.61)?** The third pick in AsCast is AsCast_Detail_Vilella, where smooth austenite makes the slow answer worse (0.1 → 10.6 points off), so AsCast goes from 2.94 to 5.57 (`figures/region_table.md`, `figures/results_table.md`).
- **Why compare with random?** To show the lights pick the *right* photos, not just more photos.
- **Why does austenite fool us?** It is smooth, so it passes the smoothness clue. In Q980_0h_WC it is also dark, so it passes both clues; in AsCast it is bright in BSE, and smoothness overrules darkness there (DECISIONS.md, step 7b).
- **The starter's Otsu also picks a cut-off per photo. Why are you better (9.95 vs 15.7)?** Our version blurs the photo much more first (blur strength picked on the training specimens; it always chose the strongest we allowed). That removes the noise speckles.
