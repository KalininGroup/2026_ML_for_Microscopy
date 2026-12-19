"""The data sets, their labels and their measured evidence, and how to score answers against labels.

    from origin.data import challenge, synthetic
    val = challenge().labelled()        # the organisers' 30 labelled recordings
    test = synthetic(seeds=range(21, 25))   # our 120 synthetic test recordings
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]      # the repository root
KIT = ROOT / "data" / "starter-kit" / "challenges" / "05-sample-instrument-beam"
RESULTS = ROOT / "reports"
SYNTHETIC = ROOT / "data" / "synthetic"
TUNING_SEEDS = range(1, 21)     # 600 synthetic recordings the thresholds were tuned on
TEST_SEEDS = range(21, 25)      # 120 synthetic recordings kept out of tuning; used to choose the method

sys.path.insert(0, str(KIT))
from baseline import classify, features  # noqa: E402  (the organisers' baseline)
from score_origin import CONTESTED, macro_f1  # noqa: E402  (the organisers' scorer)


def table(path: Path) -> dict[str, dict]:
    with open(path) as f:
        return {r["case"]: r for r in csv.DictReader(f)}


@dataclass
class Dataset:
    """Recordings in one folder: their rows of cases.csv, their labels (if any) and their measured evidence."""

    name: str
    folder: Path                 # holds cases.csv's `file` paths (series/*.npz)
    cases: dict[str, dict]
    labels: dict[str, dict]
    evidence: list[dict]

    def __len__(self):
        return len(self.evidence)

    def subset(self, keep, name: str | None = None) -> Dataset:
        """Only the recordings whose case name passes keep(case_name)."""
        return replace(self, name=name or self.name, evidence=[e for e in self.evidence if keep(e["case"])])

    def labelled(self) -> Dataset:
        return self.subset(lambda c: c in self.labels, f"{self.name}, labelled")

    def frames(self, case: str) -> dict:
        """The raw recording: frames (5 x 112 x 112 counts) and stage_nm."""
        return dict(np.load(self.folder / self.cases[case]["file"]))

    def info(self):
        """cases.csv joined with the labels, as a pandas DataFrame."""
        import pandas as pd

        rows = [self.cases[e["case"]] | {f"true_{k}": v for k, v in self.labels.get(e["case"], {}).items()
                                         if k != "case"} for e in self.evidence]
        return pd.DataFrame(rows).set_index("case")


def challenge(evidence: Path = RESULTS / "evidence.json") -> Dataset:
    """The organisers' 90 recordings: 30 labelled (validation), 60 unlabelled (their hidden test)."""
    return Dataset("challenge", KIT / "data", table(KIT / "data" / "cases.csv"),
                   table(KIT / "data" / "dev_labels.csv"), json.loads(Path(evidence).read_text()))


def synthetic(seeds=range(1, 25), evidence: Path = RESULTS / "practice" / "evidence.json") -> Dataset:
    """Our 720 recordings simulated with TEM-view (practice.py), 30 per seed; labels include the start frame."""
    keep = {f"{s:02d}" for s in seeds}
    data = Dataset("synthetic", SYNTHETIC, table(SYNTHETIC / "cases.csv"), table(SYNTHETIC / "labels.csv"),
                   json.loads(Path(evidence).read_text()))
    return data.subset(lambda c: c.split("-")[1] in keep, f"synthetic seeds {seeds.start}-{seeds.stop - 1}")


# ---------------------------------------------------------------- scoring
def score(answers: dict[str, str], data: Dataset) -> dict:
    """The challenge score: the mean of macro-F1 x 100 on all labelled recordings and on graphene + frozen protein."""
    pairs = [(data.labels[k]["origin"], a) for k, a in answers.items() if k in data.labels]
    hard = [(data.labels[k]["origin"], a) for k, a in answers.items()
            if k in data.labels and data.cases[k]["specimen"] in CONTESTED]
    return dict(cases=len(pairs), correct=sum(t == a for t, a in pairs), macro_f1_all=round(macro_f1(pairs), 1),
                macro_f1_graphene_protein=round(macro_f1(hard), 1),
                challenge_score=round((macro_f1(pairs) + macro_f1(hard)) / 2, 1))


def baseline(data: Dataset, frames: int = 5) -> dict[str, str]:
    """The organisers' baseline (starter-kit/.../baseline.py) on every recording; uses the first `frames` frames."""
    answers = {}
    for e in data.evidence:
        d = data.frames(e["case"])
        answers[e["case"]] = classify(features(d["frames"][:frames], d["stage_nm"][:frames],
                                               float(data.cases[e["case"]]["pixel_A"])))
    return answers
