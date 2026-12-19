# What is on screen in the video

The words are in [voiceover-draft.md](voiceover-draft.md). This page says what the viewer sees while they are spoken.
The times are seconds of the audio preview ([voiceover-preview.m4a](voiceover-preview.m4a)).

**Total: about 2:07** (3 seconds of title, 1:42 of voice, about 17 seconds of AI agent, 4 seconds of closing card). The form allows 2 to 3 minutes at most.

## The scenes

All the films are ready in `results/video/`: 1920 × 1080, 30 frames per second, no sound. Put each one at its "Start" second of the
voice and cut to the next one at "Cut". Nothing moves at the end of a film, so a cut can be about a second later.

| File | Start | Cut | What the viewer sees | Main text on screen |
|---|---|---|---|---|
| `title.mp4` | 3 s before the voice | 0.0 | Title, names, the current map of the challenge data | When a weak signal follows the tip in conductive AFM |
| `scene1.mp4` | 0.0 | 8.5 | Two low current curves: an insulating spot with a good tip, then a normal spot with a weak tip. They look the same | "2.1 pA" / "2.2 pA" / "Which one is it?" |
| `scene2.mp4` | 8.5 | 25.2 | The main demo: one scan, measurement by measurement (details below) | The four checks across the top; the one at work lights up |
| `scene3.mp4` | 25.2 | 42.9 | The four kinds of artifact we add, then one large number at a time | "92% of the four kinds of artifact we added, 990 of 1,076", with a bar for the closest earlier rule (21%) and two small lines, "Five other kinds of artifact: 38% caught" and "Bad readings with a normal shape: 17% caught", then "180 → 3, 98% fewer", then "1,041 → 990, 51 fewer" |
| `scene4.mp4` | 42.9 | 53.0 | Regions confirmed for thresholds 2 to 4, then flags elsewhere | "216 → 243" / "141 → 219" / "We kept 3" |
| `scene5.mp4` | 53.0 | 70.1 | The sample, the dark map from the four checks, then the two sites, the stop and the rebuilt map | "The neighbors agree, so it is called novelty" / "64 → 6.8 pA (11%)", "62 → 5.7 pA (9%)" / "Stopped at measurement 20" |
| `scene6.mp4` | 70.1 | 86.6 | Two pairs of bars: 30% loss, then 90% loss | "80 of 80 scans: warned, 0.818 → 0.835" / "80 of 80 scans: stopped, 2.090 → 0.966" |
| `scene7.mp4` | 86.6 | 97.6 | Three voltage cycles of one PTO curve slide on top of each other, then the numbers | "624 → 36 of 2,859" / "The map is no better than with no checks at all" |
| `agent.mp4` | its own recording | about 17 s long | Five kinds of artifact we did not plan for, then one real scan of the agent point by point, then two bars | "41 of 42" / "18 of 35" / "The final map is not clearly better" |
| `closing.mp4` | 97.6 | 104.9 | The three things we add, next step, code link, names, credits | "Asking the neighbors is a known idea. We add:" / "Next: test these checks on a real microscope" |

The films come from `scripts/video_scenes.py` (scene 2: `scripts/video_scene2.py`). The script reads the numbers from `results/*.csv`.
The agent scene was added on Dec 17, is not in the audio preview and has its own recording (section 8 of the voice-over).
**If we record the voice again**, change the seconds in `SCENES` at the end of that script and run it again. To see everything
together with a recording: `python scripts/video_scenes.py preview.mp4 --joined --audio docs/voiceover-preview.m4a`.

The audio preview stores nothing during its pauses. Some video editors may drop the pauses, and then the voice comes too early.

## Scene 2, step by step

The film is ready: `results/video/scene2.mp4`, 20 seconds, 1920 × 1080, no sound. **Start it at 8.5 s of the voice.** The orange
stars appear at 15.3 s of the film, and after 15.5 s nothing moves. With the preview's short pause they stay 1.4 seconds. **To hold them longer,
leave one more second of silence before scene 3** (up to 3 seconds fit), and start scene 3 and everything after it that much later. To change it, see the top of `scripts/video_scene2.py`.

It is one real run of our loop: `artificial_defect_cAFM`, `spread` strategy, seed 114, 5% added artifacts. Every number comes from it.

| Voice | Measurements | What the viewer sees |
|---|---|---|
| "From ten measurements, a Gaussian process predicts the current" | 1–10 | Ten points appear, then the predicted map fades in |
| "We check each curve's shape" | 3 | A noisy curve: red cross, "artifact" |
| "and compare it with the prediction" | 11–13 | Three readings inside the expected range |
| "If a reading looks odd" | 14 | 0.1 pA, where 8 to 86 pA was expected: "odd" |
| "we test nearby points" | 15, 16 | Both neighbors are normal, so they disagree |
| "we measure the original point again" | 17 | 22.6 pA this time: "it does not repeat: artifact" |
| The last words and the pause | 18–26 | Number 24 is odd too, and its neighbors agree: orange stars, "novelty" |

We looked through 1,200 runs and picked this one, because it shows each check in the order of the voice and makes no mistake in
its first 26 measurements. So it is an example, not a typical result, and the film says so at the bottom. The results are in scene 3.

The film shows only one run, so the caption "100 runs × 4 strategies" is in scene 3.

## Please avoid

- `results/threshold.png` in scene 4. Its text is too small for a video; `scene4.mp4` shows the same numbers.
- `results/drift-timeline.png` in scene 6. It shows a slow loss of 30% and 60%; the voice talks about a sudden loss of 30% and 90%.
- `results/maps.png`, `search.png` and `map-error.png`. They come from the electron microscope starter data, not from challenge 3.14.
- Recording the notebook for scene 2. It only draws the final picture; the points do not appear one by one.

## Look and size

- 1920 × 1080, one idea on screen at a time, no text smaller than 36 px.
- The same marks everywhere: white dot = normal, blue question mark = odd, red cross = artifact, orange star = novelty.
- Always show the shape as well as the color, so that color-blind viewers can follow.
