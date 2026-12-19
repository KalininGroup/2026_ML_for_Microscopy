"""Rank four anonymous SEM candidates, including one proofread mask."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sem.common import ROOT, seed, sha, write
from sem.expert_vote import expected_files, fitted, score_pixels
from sem.features import extract, normalize
from sem.integrity import verify_source
from sem.outputs import pack
from sem.panel import SNAPS, D, combine, predict, restore

CV = D / "grouped"


def folders():
    return [CV / f"fold{j}" for j in range(5)]


def models_hashes():
    spec = json.loads((CV / "design.json").read_text())
    files = [CV / "design.json", ROOT / "profiles/vote_lock.json"]
    for folder, h in zip(folders(), spec["folds"]):
        assert sha(folder / "fold.json") == h
        files.extend(
            [
                folder / "fold.json",
                folder / "train_4.csv",
                *[folder / f"net4_{e}.pt" for e in SNAPS],
            ]
        )
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def four(nets, x, original):
    # One shared model ensemble. The vote and network receive equal weight after standardizing.
    rows = [predict(x, group) for group in nets]
    return combine(np.stack(rows).mean(0), original)


def load():
    seed(149)
    return [restore(4, d) for d in folders()]


def score(nets, x, vote):
    if x.dtype != np.uint8 or x.shape != (384, 7, 24, 24) or vote.shape != (4,):
        raise ValueError("Invalid panel input")
    return four(nets, x, vote)


def verify():
    info = json.loads((CV / "before_test.json").read_text())
    lock = json.loads((CV / "lock.json").read_text())
    if not (
        lock["advance"]
        and lock["target"] == info["target"] == 0.95
        and info["lock"] == sha(CV / "lock.json")
        and models_hashes() == lock["assets"] == info["models"]
        and {str(f.relative_to(ROOT)): sha(f) for f in expected_files()} == info["vote"]
    ):
        raise ValueError("Expert ranker changed after calibration")
    verify_source("rank", info["code"])
    return lock


def patches(m):
    diff = (m != m[:1]).any(0)
    value = diff.astype("float32")
    result = []
    for _ in range(3):
        area = cv2.boxFilter(
            value, -1, (128, 128), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        area[:64] = 0
        area[-63:] = 0
        area[:, :64] = 0
        area[:, -63:] = 0
        y, x = np.unravel_index(area.argmax(), area.shape)
        if area[y, x] <= 0:
            break
        result.append([int(x), int(y)])
        value[y - 64 : y + 64, x - 64 : x + 64] = 0
    return result


def pixels(image, m):
    # Lossless RGB. Red is the SEM. Green and blue each carry a pair of label codes.
    assert image.shape == (1024, 1536) and m.shape == (4, 1024, 1536)
    gray = np.rint(255 * normalize(image)).astype("uint8")
    return pack(np.stack([gray, m[0] * 5 + m[1], m[2] * 5 + m[3]], -1).astype("uint8"))


def record(name, slots, m, scores, original):
    pick = int(scores.argmax())
    if (scores == scores[pick]).sum() != 1:
        raise ValueError("No unique first choice. Review the tied candidates.")
    return dict(
        case=name,
        slots=slots,
        pick=pick,
        order=[int(j) for j in np.argsort(-scores)],
        scores=scores.tolist(),
        prior=int(original.argmax()),
        diff=[int((a != m[pick]).sum()) for a in m],
        centers=patches(m),
    )


def render(dst, item):
    template = Path(__file__).with_name("rank.html").read_text()
    data = json.dumps(item, allow_nan=False, separators=(",", ":"))
    (dst / "review.html").write_text(
        template.replace("/*PANEL*/", data), encoding="utf-8"
    )


def run(image, m, dst):
    if len(m) != 4:
        raise ValueError("Expected all four candidates, one proofread")
    verify()
    original = score_pixels(image, m, fitted())
    z, _ = extract(image, m)
    results = score(load(), z, original)
    final = results["blended"]
    item = record("SEM", "1234", m, final, original)
    records = []
    for j, a in enumerate(m):
        diff = a != m[item["pick"]]
        records.append(
            dict(
                position=j + 1,
                rank=1 + int((final > final[j]).sum()),
                score=float(final[j]),
                vote=float(original[j]),
                network=float(results["panel"][j]),
                disagreement_pixels=int(diff.sum()),
            )
        )
        Image.fromarray(diff.astype("uint8") * 255).save(dst / f"difference_{j+1}.png")
    write(dst / "ranking.csv", records)
    (dst / "ranking.json").write_text(json.dumps(item, indent=2))
    item["data"] = pixels(image, m)
    render(dst, item)
    return 1 + int(item["pick"])
