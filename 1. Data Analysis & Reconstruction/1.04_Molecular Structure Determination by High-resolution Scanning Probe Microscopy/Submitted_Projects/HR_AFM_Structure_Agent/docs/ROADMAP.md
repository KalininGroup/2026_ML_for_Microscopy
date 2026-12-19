# 3-day roadmap

## Day 0: Mon 14 Dec (today)
- [ ] Copy the challenge 1.4 text from Miro into `docs/CHALLENGE_1.4.md`
- [ ] Download the BNL Box data into `data/raw/` and list what's in it (formats, # frames, labels?)
- [ ] Post the team call (docs/TEAM.md) on Slack + Miro
- [ ] Request Claude API credits; create the team Slack channel
- [ ] Push this repo to GitHub, add teammates

## Day 1: Tue 15 Dec · make it run on real data
- [ ] Opening session; ask the challenge owner (1) what counts as success and (2) are there labelled frames?
- [ ] `io.py` loads the real files (fix the GXSM variable name if needed)
- [ ] `make eval-cpt`: score segmentation against the hand-drawn COCO labels in CPTsample (precision/recall/F1/IoU)
- [ ] Tune `segment()` (`--min-area`, `--sigma`) until F1 is good, and save overlays
- [ ] Install ppafm and simulate **PTCDA** first (it ships as `examples/PTCDA_single` in ppafm) and compare it with `data/raw/PTCDA`
- [ ] Then H2Pc and TOAT: this calibrates the tip parameters and similarity metric on molecules we know
- [ ] First agent run on 1 molecule end-to-end
- **End of day:** baseline CSV for all frames and one full agent trace

## Day 2: Wed 16 Dec · make it good
- [ ] **Blind test:** give the agent the PTCDA / H2Pc / TOAT / TOAT-Cl-2Br images *without* names and check whether it recovers the right structure (this is our accuracy number)
- [ ] Halogen test: can it place Cl vs Br on TOAT-Cl-2Br?
- [ ] Then run on meteorite0–2 and report candidate structures with confidence (no ground truth, so the expert reviews them)
- [ ] Measure baseline vs. agent accuracy and SSIM
- [ ] Improve: better prompt (examples), ppafm tip height/charge, a better similarity metric
- [ ] Optional: train a small classifier on simulated images (Alldritt-style)
- [ ] Optional: Valency MCP so the agent can look up known meteorite/asphaltene structures
- **End of day:** results table + failure cases. **Code freeze at 22:00.**

## Day 3: Thu 17 Dec · ship it
- [ ] README results section with figures (overlays, exp vs. sim side by side)
- [ ] Video (3–5 min): problem → demo of the agent loop → results → limits
- [ ] Doc/poster and Miro update
- [ ] Submit before the deadline. Tag `v1.0-submission`
