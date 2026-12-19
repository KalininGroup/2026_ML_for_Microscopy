# Video — narration and shot list (≈ 2 minutes)

**Beyond Vision: Same Image, Different Revealed Preferences** — *Reverse-engineering AI decision-making in autonomous microscopy*

Team Beyond Vision · challenge 1.3, Decision-Making Forensics. Slides are 1920 × 1080 PNGs in `reports/video/`, built by `scripts/make_video_assets.py`. Every number is a held-out result from `reports/locked_eval.json` unless a slide marks it as development. The story has three steps, named in the corner of each slide: **Discover** (what does each run value?), **Explain** (a reward function that quantifies it), **Validate** (does it predict unseen choices, and does it transfer?).

## Shot list

| # | Time | Slide | Narration |
|---|---|---|---|
| 1 | 0:00–0:15 | `01_title.png` | What makes a microscopy patch valuable to an AI agent? A GPT agent picks one of twenty patches from one image, a hundred times per run. Two of three runs saw identical candidates. |
| 2 | 0:15–0:28 | `02_model.png` | We describe each patch with eleven image features. A conditional logit model turns a weighted sum of them into a choice probability. The weights form a readable reward function. |
| 3 | 0:28–0:38 | `03_protocol.png` | We fitted on the first seventy decisions and held out the last thirty. Everything was frozen, then scored once. |
| 4 | 0:38–0:54 | `04_accuracy.png` | Chance is five percent. The frozen models reach twenty, twenty-three and forty-seven percent: above chance in all three runs. The organisers' brightness baseline scores zero, four and nine of thirty; that gap was not tested. |
| 5 | 0:54–1:06 | `05_rewards.png` | Each run behaves as if it values something different. The first: strong curvature. The second: smoother, relatively bright patches. The third: fine edges. |
| 6 | 1:06–1:14 | `06_maps.png` | On the image, each run's held-out picks tend to fall where its own map is dark. |
| 7 | 1:14–1:29 | `07_contrasts.png` | Four comparisons were fixed in advance; all four met their criterion. For example, the first two runs saw the same candidates, yet separate weights predict them better than shared ones. |
| 8 | 1:29–1:39 | `08_transfer.png` | These preferences transfer poorly. Each run's own model ranks its picks above chance; another run's model does not. |
| 9 | 1:39–1:53 | `09_limits.png` | Same image, different revealed preferences. Interpretable reward functions reveal and predict them. Our limits: one image, thirty held-out decisions per run, and predictive descriptions, not mechanisms. |

Narration: 229 words over a shot list of 1 min 53 s. No shot needs more than 135 words per minute; the average is about 122, which leaves room for a breath at each slide change. Slides 5, 7 and 8 have the slowest pace on purpose: they carry the most to look at.

## Continuous narration (for recording in one take)

What makes a microscopy patch valuable to an AI agent? A GPT agent picks one of twenty patches from one image, a hundred times per run. Two of three runs saw identical candidates.

We describe each patch with eleven image features. A conditional logit model turns a weighted sum of them into a choice probability. The weights form a readable reward function.

We fitted on the first seventy decisions and held out the last thirty. Everything was frozen, then scored once.

Chance is five percent. The frozen models reach twenty, twenty-three and forty-seven percent: above chance in all three runs. The organisers' brightness baseline scores zero, four and nine of thirty; that gap was not tested.

Each run behaves as if it values something different. The first: strong curvature. The second: smoother, relatively bright patches. The third: fine edges.

On the image, each run's held-out picks tend to fall where its own map is dark.

Four comparisons were fixed in advance; all four met their criterion. For example, the first two runs saw the same candidates, yet separate weights predict them better than shared ones.

These preferences transfer poorly. Each run's own model ranks its picks above chance; another run's model does not.

Same image, different revealed preferences. Interpretable reward functions reveal and predict them. Our limits: one image, thirty held-out decisions per run, and predictive descriptions, not mechanisms.

## If the organisers' image or the held-out picks may not be shown

Three slides show the organisers' AFM image or patches: 1, 5 and 6. Slide 6 also shows where the held-out picks lie. Each has an alternate that shows neither; all other slides hold aggregate numbers only.

| Shot | Use instead | Narration |
|---|---|---|
| 1 | `01_title_public.png` (schematic illustration, marked as such) | unchanged |
| 5 | `05_rewards_public.png` (the same cards without example windows) | unchanged |
| 6, option A | `06_maps_public.png` (counts of top-1 and top-3 hits) | replace the sentence by: "In the held-out decisions, about half of each run's picks, or more, are in its model's top three of twenty." (20 words, 8 s) |
| 6, option B | drop the shot | no sentence; give 4 s each to slides 5 and 7. The video is then 213 words in 1 min 53 s |

## Notes for recording

- Say "run", not "agent's goal"; say "behaves as if", "is predicted by", "revealed preference". Do not say "the model understands", "the agent wants", "domain walls", "noise ceiling", "the runs have different objectives" or "the runs share nothing".
- Slide 3: say "held out" and "scored once". Do not say that the held-out labels were never read or never seen: an early format audit touched all records (see `docs/DATA_AUDIT.md`); what holds is that they were not used to build or select models.
- Slide 4: "above chance" is the tested statement. The brightness baseline is a description; do not say the model beats it significantly.
- Slide 5: for the second and third runs the description is at the level of feature families and direction. "Relatively bright" and the low spread on the slide refer to the patch rescaled to its own range, not to absolute brightness or contrast in the image.
- Slide 7 carries the four values; the narration does not read them. Leave it on screen for the full 15 seconds.
- Slide 8 is descriptive except for one cell (`gpt2`'s picks under the `gpt0` model). Do not say "no common preference".
- If a sentence must be cut for time, cut the slide-6 sentence first. Keep "that gap was not tested": the baseline counts and that caveat belong together.
- Recording: full-screen slides, one take per slide is enough; any screen recorder with a microphone, exported as MP4 (1080p). The repository link is spoken or added as a caption on the last slide once the submission location is decided; the slide reserves the place and shows no link.
