"""ONE-TIME script (already run on 15 Dec, result is in git): sorts the Zenodo folders into split folders.

data/raw/training/ + data/raw/testing/  ->  data/raw/{train,val,test}/{input,output}/<n>.png

  test  = the 7 images of Zenodo's testing/ folder (same test set as the paper)
  val   = 20 training images, drawn in contiguous blocks of 4 ids to limit leakage between
          neighbouring crops (assumption: neighbouring ids come from the same SEM mosaic)
  train = the rest (144)
Only needed again after scripts/download_data.py (which writes training/ and testing/).
If the organisers send an official 143/20/7 list, move the files by that list instead."""
import random
import shutil
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SEED, N_VAL, BLOCK = 0, 20, 4


def move(ids, src, dst):
    for sub in ["input", "output"]:
        (RAW / dst / sub).mkdir(parents=True, exist_ok=True)
        for n in ids:
            shutil.move(RAW / src / sub / f"{n}.png", RAW / dst / sub / f"{n}.png")


def main():
    if not (RAW / "training").exists():
        sys.exit("data/raw/training/ not found: the split folders already exist (or download first).")
    train = sorted((int(p.stem) for p in (RAW / "training/input").glob("*.png")))
    blocks = [train[k:k + BLOCK] for k in range(0, len(train), BLOCK)]
    random.Random(SEED).shuffle(blocks)
    val = sorted(sum(blocks[: N_VAL // BLOCK], []))
    move(val, "training", "val")
    move([n for n in train if n not in val], "training", "train")
    move([int(p.stem) for p in (RAW / "testing/input").glob("*.png")], "testing", "test")
    for d in ["training", "testing"]:
        shutil.rmtree(RAW / d)
    for s in ["train", "val", "test"]:
        print(s, len(list((RAW / s / "input").glob("*.png"))))
    print("val ids:", val)


if __name__ == "__main__":
    main()
