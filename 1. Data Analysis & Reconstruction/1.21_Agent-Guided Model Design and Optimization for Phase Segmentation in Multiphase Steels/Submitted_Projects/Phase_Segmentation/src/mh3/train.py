"""Train one config for a fixed time budget, then predict the validation set.

Run through scripts/train.py by the runner, never by hand:

    python scripts/train.py --run-dir results/runs/<run_id>

It reads <run_dir>/config.json (the menu settings) and <run_dir>/job.json (seed,
budget, split file, ...) and writes into the run folder:

    weights.pt          model state dict
    pred_val/<id>.png   predictions, values 0/1
    train_meta.json     epochs, steps, seconds, GPU seconds, versions

It never loads the test split.
"""

import json
import math
import os
import random
import time

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mh3._deps import IGNORE, MARTENSITE, load_pair, load_split
from mh3.config import FIXED, validate_config

# Grayscale input: smp folds the pretrained RGB first layer into one channel, so
# normalise with the mean/std of the ImageNet RGB statistics.
MEAN, STD = 0.449, 0.226

# Loss constants, module level so scripts/menu_facts.py can state them in the briefing.
FERRITE_WEIGHT = 1.0  # class weight of ferrite; martensite gets cfg["martensite_weight"]
FOCAL_GAMMA = 2.0  # focal term: (1 - p_true) ** gamma times the weighted cross entropy
DICE_WEIGHT = 1.0  # "ce+dice" and "focal+dice" add DICE_WEIGHT times the Dice loss


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_augment(cfg):
    ops = []
    if cfg["crop"] < 512:
        ops.append(A.PadIfNeeded(cfg["crop"], cfg["crop"], border_mode=0, fill=0, fill_mask=IGNORE))
        ops.append(A.RandomCrop(cfg["crop"], cfg["crop"]))
    if "flips" in cfg["augment"]:
        ops += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]
    if "brightness" in cfg["augment"]:
        ops.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5))
    if "scale" in cfg["augment"]:
        ops.append(A.Affine(scale=(0.8, 1.2), border_mode=0, fill=0, fill_mask=IGNORE, p=0.5))
    return A.Compose(ops)


class Fields(Dataset):
    def __init__(self, ids, transform=None):
        self.ids, self.transform = list(ids), transform
        self.cache = {}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        if sid not in self.cache:
            self.cache[sid] = load_pair(sid)
        image, mask = self.cache[sid]
        if self.transform is not None:
            out = self.transform(image=image[..., None], mask=mask)
            image, mask = out["image"][..., 0], out["mask"]
        x = (image.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(x))[None], torch.from_numpy(mask.astype(np.int64))


def build_model(cfg, pretrained):
    return smp.create_model(
        cfg["arch"],
        encoder_name=cfg["encoder"],
        encoder_weights=FIXED["encoder_weights"] if pretrained else None,
        in_channels=1,
        classes=2,
    )


def build_loss(cfg, device):
    weight = torch.tensor([FERRITE_WEIGHT, float(cfg["martensite_weight"])], device=device)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE, from_logits=True)

    def ce(logits, y):
        return F.cross_entropy(logits, y, weight=weight, ignore_index=IGNORE)

    def focal(logits, y, gamma=FOCAL_GAMMA):
        valid = y != IGNORE
        if not valid.any():
            return logits.sum() * 0
        ce_w = F.cross_entropy(logits, y, weight=weight, ignore_index=IGNORE, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="none"))
        return ((1 - pt) ** gamma * ce_w)[valid].mean()

    return {
        "ce": ce,
        "ce+dice": lambda lo, y: ce(lo, y) + DICE_WEIGHT * dice(lo, y),
        "focal+dice": lambda lo, y: focal(lo, y) + DICE_WEIGHT * dice(lo, y),
    }[cfg["loss"]]


def closing(mask, k=3):
    """Morphological closing of the martensite class (dilate, then erode)."""
    m = torch.from_numpy((mask == MARTENSITE).astype(np.float32))[None, None]
    pad = k // 2
    dil = F.max_pool2d(m, k, 1, pad)
    ero = -F.max_pool2d(-dil, k, 1, pad)
    return ero[0, 0].numpy().astype(np.uint8)


def train(run_dir):
    t_start = time.perf_counter()
    with open(os.path.join(run_dir, "config.json")) as fh:
        cfg = validate_config(json.load(fh))
    with open(os.path.join(run_dir, "job.json")) as fh:
        job = json.load(fh)
    if job.get("split", "val") != "val":
        raise ValueError("train.py only ever predicts the validation split")

    seed_everything(job["seed"])
    device = torch.device(job.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    split = load_split(job["split_path"])

    train_ds = Fields(split["train"], build_augment(cfg))
    batch = min(FIXED["batch_size"], len(train_ds))
    loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, drop_last=len(train_ds) >= batch,
        num_workers=job.get("workers", 4 if cuda else 0), pin_memory=cuda,
        generator=torch.Generator().manual_seed(job["seed"]),
    )

    model = build_model(cfg, job.get("pretrained", True)).to(device)
    loss_fn = build_loss(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=FIXED["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    budget = float(job.get("budget_s", FIXED["budget_s"]))
    max_epochs = job.get("max_epochs")
    epoch = steps = 0
    losses = []
    t_train = time.perf_counter()

    def progress():
        frac = (time.perf_counter() - t_train) / budget
        if max_epochs:
            frac = max(frac, epoch / max_epochs)
        return min(frac, 1.0)

    done = False
    while not done:
        model.train()
        for x, y in loader:
            # Cosine decay over the budget: the last steps use a small learning
            # rate, so the final weights (the ones we score) are less noisy.
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * 0.5 * (1 + math.cos(math.pi * progress()))
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
            steps += 1
            if time.perf_counter() - t_train >= budget:
                done = True
                break
        epoch += 1
        # one line per epoch in train.log, so the agent GUI can show training live
        print(f"epoch {epoch} steps {steps} loss {sum(losses[-50:]) / max(1, len(losses[-50:])):.4f} "
              f"t {time.perf_counter() - t_train:.0f}/{budget:.0f}s", flush=True)
        if max_epochs and epoch >= max_epochs:
            done = True
    if cuda:
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_train

    torch.save(model.state_dict(), os.path.join(run_dir, "weights.pt"))

    t_pred = time.perf_counter()
    model.eval()
    out_dir = os.path.join(run_dir, "pred_val")
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        for sid in split["val"]:
            x, _ = Fields([sid])[0]
            with torch.autocast("cuda", enabled=cuda):
                pred = model(x[None].to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
            if cfg["postprocess"] == "closing":
                pred = closing(pred)
            Image.fromarray(pred).save(os.path.join(out_dir, f"{sid}.png"))
    if cuda:
        torch.cuda.synchronize()
    pred_s = time.perf_counter() - t_pred

    meta = {
        "epochs": epoch,
        "steps": steps,
        "train_seconds": train_s,
        "predict_seconds": pred_s,
        "gpu_seconds": (train_s + pred_s) if cuda else 0.0,
        "total_seconds": time.perf_counter() - t_start,
        "final_loss": float(np.mean(losses[-10:])) if losses else None,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
        "batch_size": batch,
        "n_train": len(train_ds),
        "n_val": len(split["val"]),
        "torch": torch.__version__,
        "smp": smp.__version__,
    }
    with open(os.path.join(run_dir, "train_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta
