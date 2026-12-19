"""Video subtitles: the shipped SRT matches the narration and the scene timing."""
import json
import re
import sys
import unittest
from pathlib import Path

VIDEO = Path(__file__).resolve().parents[1] / "docs" / "video"
sys.path.insert(0, str(VIDEO))
from make_video import LEAD, srt  # noqa: E402


def cues(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        a, b = (sum(float(x) * m for x, m in zip(t.replace(",", ".").split(":"), (3600, 60, 1)))
                for t in lines[1].split(" --> "))
        out.append((a, b, lines[2:]))
    return out


class TestSrt(unittest.TestCase):
    def setUp(self):
        self.scenes = json.loads((VIDEO / "scenes.json").read_text())

    def test_shipped_srt_is_current(self):
        self.assertEqual((VIDEO / "MIC-challenge-3-24_Video.srt").read_text(), srt(self.scenes))

    def test_text_and_timing(self):
        c = cues(srt(self.scenes))
        words = " ".join(" ".join(l) for _, _, l in c).split()
        self.assertEqual(words, " ".join(s["narration"] for s in self.scenes).split())
        self.assertNotIn("{", " ".join(words))                                # no unfilled placeholders
        self.assertTrue(all(len(l) <= 2 and max(map(len, l)) <= 42 for _, _, l in c))
        starts = [a for a, _, _ in c]
        self.assertEqual(starts, sorted(starts))
        self.assertTrue(all(b > a for a, b, _ in c))
        end = self.scenes[-1]["start_s"] + LEAD + self.scenes[-1]["narration_s"]
        self.assertAlmostEqual(c[-1][1], end, delta=0.002)

    def test_narration_file_matches_scenes(self):
        lines = (VIDEO / "narration.txt").read_text().splitlines()
        self.assertEqual(lines, [s["narration"] for s in self.scenes])
        self.assertFalse(any(re.search(r"\{\w+\}", l) for l in lines))


if __name__ == "__main__":
    unittest.main()
