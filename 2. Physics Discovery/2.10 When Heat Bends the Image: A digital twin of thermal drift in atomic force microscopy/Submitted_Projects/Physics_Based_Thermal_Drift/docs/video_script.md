# Video script

The presentation video (2:09) has 8 slides and one narration section per slide:

* slides: [`slides/deck.pptx`](slides/deck.pptx) ([PDF](slides/deck.pdf), PNG exports in `slides/png/`),
  built with `node scripts/deck/build_deck.js` (needs `npm install pptxgenjs` in `scripts/deck/`);
  the large AFM panels come from `python scripts/deck/make_hero.py`. [`slides.md`](slides.md) is the
  plain-text outline of the same slides;
* narration: [`narration.md`](narration.md) (301 words, about 2:09 at 150 words/min), exported as plain
  text to [`elevenlabs/full_plain.txt`](elevenlabs/full_plain.txt) for the AI voice-over.

The audio is aligned to the slides with Whisper, and the slides change in a 1 s pause between sections.
