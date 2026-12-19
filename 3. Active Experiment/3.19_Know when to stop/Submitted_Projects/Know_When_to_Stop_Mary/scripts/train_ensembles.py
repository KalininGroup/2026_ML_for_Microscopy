"""Step 1: load or train the 5-member BSE and SE ensembles for all three folds.

Existing .pt files are loaded, missing ones are trained and saved
(GPU strongly recommended: about 30 models in total).

    python scripts/train_ensembles.py                 # load, train only what is missing
    python scripts/train_ensembles.py --no-train      # fail if any model is missing
    python scripts/train_ensembles.py --dir /content/drive/MyDrive/michack_models_v2
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reliable_sem.core import Dataset  # noqa: E402

from stop_policy import config as C  # noqa: E402
from stop_policy.model import count_models  # noqa: E402
from stop_policy.predict import test_records  # noqa: E402
from stop_policy.train import fold_ensembles  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="folder for models and outputs (default: config.work_dir())")
    ap.add_argument("--data", default=str(C.data_dir()))
    ap.add_argument("--no-train", action="store_true")
    a = ap.parse_args()
    if a.dir:
        os.environ["STOP_POLICY_DIR"] = a.dir
    folder, device = C.work_dir(), C.get_device()
    print("work dir:", folder, "| device:", device, "| models found:", count_models(folder))

    dataset = Dataset(a.data)
    ens = fold_ensembles(dataset, folder, device, allow_train=not a.no_train)
    rows = test_records(dataset, ens, device, folder / "test_records.csv")
    print(f"saved {len(rows)} test records to {folder / 'test_records.csv'}")


if __name__ == "__main__":
    main()
