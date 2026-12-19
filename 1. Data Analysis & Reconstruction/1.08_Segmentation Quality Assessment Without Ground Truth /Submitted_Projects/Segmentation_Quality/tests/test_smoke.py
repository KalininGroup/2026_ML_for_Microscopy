"""Quick checks that need no challenge data. Run: python tests/test_smoke.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlabeled.features import shape_cues  # noqa: E402
from unlabeled.metrics import dice  # noqa: E402
from unlabeled.model import fit_and_score, load_training  # noqa: E402


def test_shape_cues_on_a_ball():
    z, y, x = np.ogrid[:40, :40, :40]
    ball = (z - 20) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 12 ** 2
    cues = shape_cues(ball, rings=True)
    assert cues["volume"] == ball.sum()
    assert 0 <= cues["closed"] <= 1


def test_dice():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0


def test_scores_from_training_tables():
    for prefix in ("CryoET", "WL"):
        train = load_training(prefix)
        one = train["source"].iloc[0]
        test = train[train["source"] == one].head(10)
        score = fit_and_score(train[train["source"] != one], test, prefix)
        assert len(score) == len(test) and np.isfinite(score).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
