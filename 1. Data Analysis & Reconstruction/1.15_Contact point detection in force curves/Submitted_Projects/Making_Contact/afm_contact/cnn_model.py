# Author: William W. Hyatt II

"""Locate the point of contact using a 1D CNN."""

from time import perf_counter

import numpy as np
import torch
from torch import nn


def features(force):
    """Measure how the force changes on either side of each sample."""
    f = np.asarray(force, dtype=np.float64)
    channels = [np.log1p((f - f.min(axis=1, keepdims=True)) * 3)]
    for k in (1, 4, 12, 24):
        padded = np.pad(f, ((0, 0), (k, k)), mode="edge")
        channels.extend([
            np.arcsinh((f - padded[:, :-2*k]) / (0.08*k)),
            np.arcsinh((padded[:, 2*k:] - f) / (0.08*k)),
        ])
    channels.append(np.broadcast_to(np.linspace(-1.5, 1.5, f.shape[1]), f.shape))
    return torch.tensor(np.stack(channels, axis=1), dtype=torch.float32)


def network():
    """Build a CNN that looks at the force curve over several window sizes."""
    layers = []
    channels = 10
    for dilation in (1, 2, 4, 8, 16):
        layers.extend([
            nn.Conv1d(channels, 16, 5, padding=2*dilation, dilation=dilation),
            nn.BatchNorm1d(16),
            nn.SiLU(),
        ])
        channels = 16
    return nn.Sequential(*layers, nn.Conv1d(16, 1, 1))


def train_model(X, target, threads=2, epochs=18, *, device="cpu", seed=100, history=None):
    """Train the CNN using a small window around each annotated contact point."""
    start = perf_counter()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    X = X.to(device)
    density = torch.from_numpy(np.diff(target, axis=1, prepend=0).astype(np.float32)).to(device)
    t = torch.arange(target.shape[1], device=device)
    kernel = torch.softmax(-0.5 * ((t[:, None] - t) / 1.7).square(), dim=1)
    labels = density @ kernel
    net = network().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0004)
    for epoch in range(epochs):
        if history is not None:
            running = torch.zeros((), device=device)
        for batch in torch.randperm(len(X), device=device).split(64):
            optimizer.zero_grad()
            logits = net(X[batch]).squeeze(1)
            loss = nn.functional.cross_entropy(logits, labels[batch])
            loss.backward()
            optimizer.step()
            if history is not None:
                running += loss.detach() * len(batch)
        if history is not None:
            history.append(dict(step=epoch+1, loss=running.item()/len(X),
                                learning_rate=optimizer.param_groups[0]["lr"],
                                elapsed_seconds=perf_counter()-start))
        schedule.step()
    return net.eval()


@torch.no_grad()
def scores(model, X):
    """Calculate the probability that contact has occurred by each sample."""
    device = next(model.parameters()).device
    logits = torch.cat([model(batch.to(device))[:, 0, :] for batch in X.split(128)])
    return logits.softmax(dim=1).cumsum(dim=1).cpu().numpy()


def save(model, path):
    """Save the trained CNN weights."""
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def load(path, threads, *, device="cpu"):
    """Load the CNN weights on the selected CPU or GPU."""
    torch.set_num_threads(threads)
    net = network()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()
