"""FROZEN training entry point used by B0, B1, B2 and B3.

python -m steelseg.train --variant b1 --dir variants/b1_human --try 3 \
    --hypothesis "Dice loss helps thin martensite" --source "doi:..."

Trains on train, picks the best epoch on val (mIoU), saves outputs/<run_id>/, appends one line to logs/<variant>/runs.jsonl.
The variant dir must hold config.yaml and model.py (see variants/b0_baseline/model.py for the contract)."""
import argparse
import importlib.util
import json
import random
import shutil
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from . import logs
from .data import SteelDataset, default_train_transform
from .metrics import IGNORE, score
from .spec import ROOT, load_spec


def load_variant(vdir):
    cfg = yaml.safe_load((vdir / "config.yaml").read_text()) or {}
    spec = importlib.util.spec_from_file_location("variant_model", vdir / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return cfg, mod


def default_loss(logits, target):
    """Cross-entropy + soft Dice, both ignoring 255."""
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    keep = (target != IGNORE).unsqueeze(1).float()
    prob = logits.softmax(1) * keep
    onehot = F.one_hot(target.clamp(max=logits.shape[1] - 1), logits.shape[1]).permute(0, 3, 1, 2).float() * keep
    inter, denom = (prob * onehot).sum((0, 2, 3)), (prob + onehot).sum((0, 2, 3))
    return ce + (1 - ((2 * inter + 1) / (denom + 1)).mean())


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets, ids = [], [], []
    for x, y, i in loader:
        p = model(x.to(device)).argmax(1).cpu().numpy()
        preds += list(p); targets += list(y.numpy()); ids += list(i)
    return preds, targets, ids


def train(variant, vdir, seed, try_no=None, hypothesis="", reason="", source="", tag=""):
    spec = load_spec()
    budget = spec["budget"]
    vdir = (ROOT / vdir).resolve()
    run_id = logs.new_run_id(variant)
    out = ROOT / "outputs" / run_id
    out.mkdir(parents=True)
    shutil.copy(vdir / "config.yaml", out); shutil.copy(vdir / "model.py", out)
    record = dict(run_id=run_id, variant=variant, try_no=try_no, tag=tag, git_commit=logs.git_commit(),
                  seed=seed, hypothesis=hypothesis, reason=reason, source=source, hardware=logs.hardware())
    t0 = time.time()
    try:
        cfg, mod = load_variant(vdir)
        record["config"] = cfg
        set_seed(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = mod.build_model(cfg).to(device)
        loss_fn = getattr(mod, "build_loss", lambda c: default_loss)(cfg)
        tf = getattr(mod, "train_transform", default_train_transform)
        opt = (mod.build_optimizer(cfg, model.parameters()) if hasattr(mod, "build_optimizer")
               else torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-4)))
        epochs = min(int(cfg.get("epochs", 30)), budget["max_epochs"])
        bs = int(cfg.get("batch_size", 8))
        g = torch.Generator().manual_seed(seed)
        tr = DataLoader(SteelDataset("train", tf), batch_size=bs, shuffle=True, generator=g, drop_last=True)
        va = DataLoader(SteelDataset("val"), batch_size=bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, history, stopped = -1.0, [], "max_epochs"
        for ep in range(epochs):
            model.train()
            tot = 0.0
            for x, y, _ in tr:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            sched.step()
            m = score(*predict(model, va, device)[:2])
            history.append({"epoch": ep, "train_loss": tot / max(len(tr), 1), "val_miou": m["miou"]})
            if m["miou"] > best:
                best, best_m = m["miou"], m | {"epoch": ep}
                torch.save(model.state_dict(), out / "best.pt")
            if (time.time() - t0) / 60 > budget["max_minutes_per_try"]:
                stopped = "time_limit"; break
        best_m.pop("per_image_frac_err_pp", None)
        record |= dict(status="ok", stopped_by=stopped, val=best_m, history=history, weights=str(out / "best.pt"))
    except Exception:
        record |= dict(status="crashed", error=traceback.format_exc()[-3000:])
    record["train_minutes"] = round((time.time() - t0) / 60, 2)
    (out / "result.json").write_text(json.dumps(record, indent=1, default=str))
    logs.append(variant, "runs.jsonl", record)
    print(json.dumps({k: record.get(k) for k in ["run_id", "status", "val", "train_minutes"]}, indent=1, default=str))
    return record


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--variant", required=True, choices=["b0", "b1", "b2", "b3"])
    a.add_argument("--dir", required=True)
    a.add_argument("--seed", type=int, default=None)
    a.add_argument("--try", dest="try_no", type=int)
    a.add_argument("--hypothesis", default=""); a.add_argument("--reason", default="")
    a.add_argument("--source", default=""); a.add_argument("--tag", default="", help="e.g. final-seed1")
    args = a.parse_args()
    seed = args.seed if args.seed is not None else load_spec()["seeds"]["development"]
    train(args.variant, args.dir, seed, args.try_no, args.hypothesis, args.reason, args.source, args.tag)
