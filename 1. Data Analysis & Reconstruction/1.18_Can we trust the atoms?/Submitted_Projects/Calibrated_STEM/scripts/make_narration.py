"""Turn docs/narration.md into ElevenLabs-ready texts and estimate the video length.

Writes docs/elevenlabs/:
  full_with_breaks.txt  one text, slides separated by <break time="1.0s" /> (Multilingual v2 /
                        Flash / Turbo models; Eleven v3 ignores SSML breaks)
  full_plain.txt        one text, slides separated by a blank line, no tags: for ANY model
                        (e.g. Eleven v4); build_video.py --align finds the slide boundaries
  slide_01.txt ...      one text per slide (most robust: generate 8 clips, the build script adds
                        exactly 1 s between them)
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAP_S = 1.0


def load():
    md = (ROOT / "docs" / "narration.md").read_text(encoding="utf-8")
    parts = re.split(r"^## Slide (\d+)\s*$", md, flags=re.M)[1:]
    return [(int(parts[i]), " ".join(parts[i + 1].split())) for i in range(0, len(parts), 2)]


def spoken_words(text):
    """Word count as spoken: '0.956' is read 'zero point nine five six' (5 words)."""
    n = 0
    for w in text.split():
        m = re.fullmatch(r"\W*(\d+)\.(\d+)\W*", w)
        n += 2 + len(m.group(2)) if m else 1
    return n


def main():
    slides = load()
    out = ROOT / "docs" / "elevenlabs"
    out.mkdir(exist_ok=True)
    for n, text in slides:
        (out / f"slide_{n:02d}.txt").write_text(text + "\n", encoding="utf-8")
    full = f'\n<break time="{GAP_S:.1f}s" />\n'.join(t for _, t in slides)
    (out / "full_with_breaks.txt").write_text(full + "\n", encoding="utf-8")
    (out / "full_plain.txt").write_text("\n\n".join(t for _, t in slides) + "\n", encoding="utf-8")
    words = [spoken_words(t) for _, t in slides]
    total = sum(words)
    print("spoken words per slide:", words, "total", total, "| characters", len(full))
    gaps = GAP_S * (len(slides) - 1) + 0.5 + 1.5  # gaps + lead-in + tail used by build_video.py
    for wpm in (140, 150, 160, 170):
        print(f"  at {wpm} wpm: speech {60 * total / wpm:5.1f} s + gaps {gaps:.1f} s = {60 * total / wpm + gaps:5.1f} s")


if __name__ == "__main__":
    main()
