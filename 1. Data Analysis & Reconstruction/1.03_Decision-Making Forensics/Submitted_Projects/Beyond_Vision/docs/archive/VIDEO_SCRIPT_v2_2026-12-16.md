# Video — narration and shot list (≈ 2 minutes)

**Beyond Vision: Same Image, Different Preferences** — *Reverse-engineering AI decision-making in autonomous microscopy*

Team Beyond Vision · challenge 1.3, Decision-Making Forensics. Slides are 1920 × 1080 PNGs in `reports/video/`, built by `scripts/make_video_assets.py`. Every number is a held-out (LOCKED) result from `reports/locked_eval.json` unless a slide marks it as development (DEV).

| # | Time | Slide | Narration |
|---|---|---|---|
| 1 | 0:00–0:14 | `01_title.png` | An AI agent looks at twenty small patches of one microscope image and picks one, a hundred times per run. We see only the patches and the picks. What does it behave as if it values? |
| 2 | 0:14–0:27 | `02_model.png` | We describe each patch with eleven simple image features and fit a small choice model: a weighted sum, turned into a probability over the twenty candidates. |
| 3 | 0:27–0:40 | `03_protocol.png` | The last thirty decisions of every run were locked away. Models, baselines and the comparisons to test were frozen and reviewed before those labels were opened, once. |
| 4 | 0:40–0:58 | `04_accuracy.png` | On the held-out decisions, chance is five percent. Our frozen models reach twenty, twenty-three and forty-seven percent: above chance in all three runs. The organisers' brightness baseline gets zero, four and nine of thirty, a gap we did not test. |
| 5 | 0:58–1:14 | `05_rewards.png` | The first run behaves as if it prefers strong curvature: dark valleys and band edges. The second, smoother patches that are bright for their own range. The third, fine edges with little spread once each patch is rescaled to its own range. |
| 6 | 1:14–1:22 | `06_maps.png` | On the image, each run's held-out picks tend to fall where its own map is dark. |
| 7 | 1:22–1:31 | `07_contrasts.png` | Four comparisons were fixed in advance. All four met their criterion on the held-out decisions. |
| 8 | 1:31–1:41 | `08_transfer.png` | The runs show different revealed preference patterns: only each run's own model ranks its picks above chance. |
| 9 | 1:41–1:56 | `09_limits.png` | The limits: one image, thirty held-out decisions per run, and predictive models of behaviour, not the agent's reasoning or prompt. Everything, including what did not hold up, is logged in the repository. |

Narration: 251 words; about 1 min 40 s at 150 words per minute, leaving room for pauses within two minutes.

## Notes for recording

- Say "run", not "agent's goal"; say "behaves as if", "is predicted by", "revealed preference pattern". Do not say "the model understands", "the agent wants", "domain walls", "noise ceiling", "the runs have different objectives" or "the runs share nothing".
- Slide 5: for the second and third runs name families and direction, not single weights. "Little spread" refers to the patch rescaled to its own range, not to absolute contrast in the image.
- Slide 7 carries the four values; the narration does not need to read them. Leave it on screen for the full nine seconds.
- Slide 8 is descriptive except for one cell (`gpt2`'s picks under the `gpt0` model). Do not say "no common preference".
- If a sentence must be cut for time, cut "a gap we did not test" last: the baseline counts and that caveat belong together. Cut the slide-6 sentence first.
- Slides `01_title.png` and `06_maps.png` show the organisers' AFM image; `06_maps.png` also shows where the held-out picks lie. Check the data-sharing terms before publishing the video outside the judging process (`docs/SUBMISSION_CHECKLIST.md`).
- Recording: full-screen slides, one take per slide is enough; any screen recorder with a microphone, exported as MP4 (1080p). The repository link on the last slide is spoken or added as a caption once the submission location is decided.
