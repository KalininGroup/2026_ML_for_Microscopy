"""Training one ensemble member, and load-or-train per fold.

Only training-specimen regions are ever passed in here; the held-out
specimen of a fold is never seen during training.
"""

import time

import numpy as np
import torch

from . import config as C
from .data import augment_noise, load_items, sample_batch
from .model import UNetGN, load_model, loss_fn, model_path


def train_member(dataset, regions, seed, views, device):
    """Train one U-Net on random crops of the given regions and views.

    AdamW + OneCycle; the returned model is the weight average of the
    last (1 - AVG_FROM) share of training, updated once per epoch.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    items = load_items(dataset, regions, views, device)
    model = UNetGN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    total = C.EPOCHS * C.STEPS_PER_EPOCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=C.LR, total_steps=total, pct_start=C.PCT_START)
    avg = torch.optim.swa_utils.AveragedModel(model)
    for step in range(total):
        model.train()
        x, y = augment_noise(*sample_batch(items))
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        sched.step()
        if step >= int(total * C.AVG_FROM) and step % C.STEPS_PER_EPOCH == 0:
            avg.update_parameters(model)
    return avg.module.eval()


def load_or_train(path, dataset, regions, seed, views, device, allow_train=True):
    """Load a saved member if it exists; otherwise train it and save it."""
    if path.exists():
        return load_model(path, device)
    if not allow_train:
        raise FileNotFoundError(f"{path} is missing and training is disabled")
    m = train_member(dataset, regions, seed, views, device)
    torch.save(m.state_dict(), path)
    return m


def fold_ensembles(dataset, folder, device, modalities=("BSE", "SE"), n=C.N_MEMBERS, allow_train=True, verbose=True):
    """{(modality, held_out): [models]} for every specimen-held-out fold."""
    out, t0 = {}, time.time()
    for held_out, train, _test in dataset.folds():
        for modality in modalities:
            views = C.MODALITIES[modality]
            out[(modality, held_out)] = [
                load_or_train(model_path(folder, modality, held_out, k), dataset, train, k, views, device, allow_train)
                for k in range(n)
            ]
        if verbose:
            print(f"[test={held_out}] ensembles ready | {time.time() - t0:.0f}s")
    return out
