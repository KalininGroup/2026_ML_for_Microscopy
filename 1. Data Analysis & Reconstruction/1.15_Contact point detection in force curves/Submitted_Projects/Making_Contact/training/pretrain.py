# Author: William W. Hyatt II

"""Train the same U-Net with or without pretraining on raw retraction curves."""

import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from afm_contact.contact_model import N_POINTS
from afm_contact import rescnn, v2_models


def spec(epochs):
    """Set the U-Net training parameters for the requested number of epochs."""
    if not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("finetune_epochs must be a positive integer")
    return dict(v2_models.spec_for(6), epochs=int(epochs), tail=0.75)


def _masked(x):
    """Mask six sections of each curve and fill the gaps by linear interpolation."""
    blocks = x.reshape(len(x), 6, 51)
    dims = (len(x), 6, 1)
    length = torch.randint(8, 25, dims, device=x.device)
    left = (torch.rand(dims, device=x.device) * (50-length)).long()
    right = left + length + 1
    offset = torch.arange(51, device=x.device)
    mask = (left < offset) & (offset < right)
    line = torch.lerp(blocks.gather(2, left), blocks.gather(2, right),
                      (offset-left)/(right-left))
    filled = torch.where(mask, line, blocks).reshape_as(x)
    residual = torch.asinh((x-filled) / 0.1)
    return filled, residual, mask.reshape_as(x)


def _force(batch):
    """Check that each curve has 306 finite force values and convert the batch to float32."""
    x = np.asarray(batch, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_POINTS or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty batch of 306-sample force traces")
    return np.ascontiguousarray(x)


def _pretrain(net, batches, steps, device, log):
    """Train the U-Net to reconstruct the masked sections of each force curve."""
    batches = iter(batches)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    running = torch.zeros((), device=device)
    last = 0
    for step in range(1, steps+1):
        try:
            x = _force(next(batches))
        except StopIteration as exc:
            raise ValueError(f"Missing raw batch {step} of {steps}") from exc
        filled, target, mask = _masked(torch.as_tensor(x, device=device))
        prediction = net(filled + .02 * torch.randn_like(filled))
        error = F.smooth_l1_loss(prediction, target, reduction="none")
        loss = (error * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        running += loss.detach()
        if step % 100 == 0 or step == steps:
            log("pretrain", step, running.item()/(step-last))
            running.zero_()
            last = step


def _initialize(cfg, batches, device, seed, steps, log):
    """Transfer the pretrained weights if available and start with a new contact prediction layer."""
    if steps:
        torch.manual_seed(seed)
        encoder = v2_models.build_model(cfg).to(device)
        _pretrain(encoder, batches, steps, device, log)
    torch.manual_seed(seed)
    net = v2_models.build_model(cfg).to(device)
    if steps:
        net.branches.load_state_dict(encoder.branches.state_dict())
        net.blocks.load_state_dict(encoder.blocks.state_dict())
        for layer in net.modules():
            if isinstance(layer, torch.nn.BatchNorm1d):
                layer.reset_running_stats()
    return net


def train(values, target, batches, *, device, seed, ssl_steps, finetune_epochs, history=None):
    """Train the U-Net to identify the point of contact using the annotated curves."""
    start = perf_counter()
    cfg = spec(finetune_epochs)
    if (not isinstance(ssl_steps, (int, np.integer)) or ssl_steps < 0
            or (ssl_steps and batches is None)):
        raise ValueError("Use nonnegative ssl_steps and supply raw batches for pretraining")
    values = _force(values)
    target = np.asarray(target, dtype=np.float32)
    if (target.shape != values.shape or not np.isfinite(target).all()
            or (np.diff(target, axis=1) < 0).any() or (target[:, 0] < 0).any()
            or (target[:, -1] != 1).any()):
        raise ValueError("Expected one empirical contact CDF per force trace")

    def log(stage, step, loss):
        """Check the loss and record it along with the elapsed training time."""
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {stage} loss at step {step}")
        if history is not None:
            history.append(dict(stage=stage, step=step, loss=loss,
                                elapsed_seconds=perf_counter()-start))

    net = _initialize(cfg, batches, device, seed, int(ssl_steps), log)
    x = torch.as_tensor(values, device=device)
    y = torch.as_tensor(np.ascontiguousarray(target), device=device)
    density, cost = v2_models.targets(y, cfg["smoothing"], cfg["tail"])
    lr = cfg["learning_rate"]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=lr/12)
    for epoch in range(1, cfg["epochs"]+1):
        running = torch.zeros((), device=device)
        for rows in torch.randperm(len(x), device=device).split(cfg["batch_size"]):
            logits = net(rescnn.augment(x[rows]))
            p = logits.softmax(1)
            crps = (p.cumsum(1)-y[rows]).square().sum(1).mean()
            loss = F.cross_entropy(logits, density[rows]) + cfg["crps"]*crps
            loss = loss + (p * cost[rows]).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.detach()*len(rows)
        log("finetune", epoch, running.item()/len(x))
        schedule.step()
    return net.eval()
