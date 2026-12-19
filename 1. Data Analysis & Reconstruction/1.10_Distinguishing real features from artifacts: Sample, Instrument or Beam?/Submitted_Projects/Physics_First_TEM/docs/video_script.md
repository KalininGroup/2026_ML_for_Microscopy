# Video script

- Slides: `python scripts/make_deck.py` renders [`slides.pdf`](slides.pdf) and `slides/slide_NN.png` (8 slides, 1920x1080). Numbers are read from `results/`; image panels come from our own TEM-view simulations (`sim_data/v2`, not in the repository).
- Narration: [`narration.md`](narration.md), one section per slide, read by a synthetic voice (ElevenLabs, Eleven v4) from `elevenlabs/full_plain.txt`.
- Video: `python scripts/make_deck.py --video audio/full.mp3 --out video/mic110.mp4 --kit-python <python with faster-whisper>`. The team's video kit (outside this repository) aligns the audio with Whisper, cuts it between slides and joins the pieces with 1 s of silence. The title slide is animated. Final length 2:09.
- `slides.md` is the plain-text outline of the same deck. `video/slides.pdf` is an earlier version. Older scripts are in the git history; some carried claims that were later corrected (`lab_notebook.md`, sections 17 and 18).
