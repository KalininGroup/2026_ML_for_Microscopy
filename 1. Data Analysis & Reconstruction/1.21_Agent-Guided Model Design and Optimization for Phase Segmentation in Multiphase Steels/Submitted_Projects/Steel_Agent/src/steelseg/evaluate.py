"""FROZEN test evaluation. Use ONLY for the final runs (best config of each variant, 3 seeds).

python -m steelseg.evaluate --run-id b2-20261216-101500 --final
Writes outputs/<run_id>/test_preds/*.png and one line in logs/<variant>/test_results.jsonl."""
import argparse
import json

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from . import logs
from .data import SteelDataset
from .metrics import score
from .spec import ROOT
from .train import load_variant, predict


def evaluate(run_id, split="test"):
    out = ROOT / "outputs" / run_id
    cfg, mod = load_variant(out)  # uses the config/model copy saved with the run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mod.build_model(cfg | {"pretrained": False}).to(device)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    preds, targets, ids = predict(model, DataLoader(SteelDataset(split), batch_size=4), device)
    pdir = out / f"{split}_preds"; pdir.mkdir(exist_ok=True)
    for p, i in zip(preds, ids):
        Image.fromarray(p.astype(np.uint8)).save(pdir / f"{i}.png")
    m = score(preds, targets) | {"image_ids": ids}
    run = json.loads((out / "result.json").read_text())
    rec = dict(run_id=run_id, variant=run["variant"], tag=run.get("tag"), seed=run["seed"], split=split, metrics=m)
    logs.append(run["variant"], f"{split}_results.jsonl", rec)
    print(json.dumps(m, indent=1))
    return rec


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--run-id", required=True)
    a.add_argument("--split", default="test", choices=["val", "test"])
    a.add_argument("--final", action="store_true", help="required for split=test")
    args = a.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Test set is for final runs only. Add --final if this is one.")
    evaluate(args.run_id, args.split)
