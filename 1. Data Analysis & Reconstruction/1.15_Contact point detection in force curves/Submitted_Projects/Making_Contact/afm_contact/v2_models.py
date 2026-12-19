# Author: William W. Hyatt II

"""Train and compare models for finding the contact point on a retraction curve."""

import math
import random
from time import monotonic, perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .contact_model import N_POINTS
from . import rescnn
from . import search_models


_BASE = dict(kind="rescnn", width=24, epochs=20, batch_size=96, learning_rate=0.003,
             physics=False, noise=1.0, smoothing=1.7, crps=0.04, tail=0.0, dropout=0.08)
_CONTROLS = (
    {},
    dict(kind="unet", physics=True, tail=0.75),
    dict(physics=True),
    dict(tail=0.75),
    dict(kind="tcn"),
    dict(kind="attention", width=48),
    dict(kind="unet"),
    dict(kind="unet", physics=True),
)


def spec_for(index):
    """Use the trial number to reproduce the model and training settings."""
    if index < 0:
        raise ValueError("Expected a nonnegative trial index")
    if index < len(_CONTROLS):
        return {**_BASE, **_CONTROLS[index]}
    kinds = ("rescnn", "unet", "attention", "unet", "rescnn", "tcn", "unet", "rescnn")
    rng = random.Random(76217 + int(index))
    return dict(
        kind=kinds[index % len(kinds)], width=rng.choice([12, 24, 36, 48, 60]),
        epochs=rng.choice([12, 20, 28, 36, 48]), batch_size=rng.choice([64, 96, 128]),
        learning_rate=math.exp(rng.uniform(math.log(0.001), math.log(0.005))),
        physics=rng.choice([False, True]), noise=rng.choice([0., 0.5, 1., 1.5]),
        smoothing=rng.choice([0.8, 1.25, 1.7, 2.5]), crps=rng.choice([0.01, 0.04, 0.08, 0.12]),
        tail=rng.choice([0., 0.25, 0.5, 1., 1.75]), dropout=rng.choice([0.04, 0.08, 0.15, 0.22]),
    )


class UNetBlocks(nn.Module):
    """Combine the local features around contact with the overall trend in the curve."""

    def __init__(self, width):
        """Set up the U-Net layers at resolutions of 306, 153 and 51 samples."""
        super().__init__()
        w = width
        self.full = rescnn.ResidualBlock(w, 1)
        self.half_res = nn.Sequential(nn.AvgPool1d(2), nn.Conv1d(w, 2*w, 1),
                                      rescnn.ResidualBlock(2*w, 1))
        self.center = nn.Sequential(nn.AvgPool1d(3), nn.Conv1d(2*w, 3*w, 1),
                                    *(rescnn.ResidualBlock(3*w, d) for d in (1, 3, 6)))
        self.up_half = nn.Sequential(nn.Conv1d(5*w, 2*w, 1), rescnn.ResidualBlock(2*w, 1))
        self.up_full = nn.Sequential(nn.Conv1d(3*w, w, 1), rescnn.ResidualBlock(w, 1))

    @staticmethod
    def merge(skip, coarse):
        """Match the two resolutions and join the features from both layers."""
        up = F.interpolate(coarse, size=skip.shape[-1], mode="linear", align_corners=False)
        return torch.cat((skip, up), dim=1)

    def forward(self, x):
        """Combine the features at each scale to recover the original sample spacing."""
        full = self.full(x)
        half = self.half_res(full)
        context = self.up_half(self.merge(half, self.center(half)))
        return self.up_full(self.merge(full, context))


def retract_features(s):
    """Measure how far the force drops and how much it recovers around each sample."""
    s = s - s.amin(1, keepdim=True)
    left_floor = s.cummin(1).values
    right_peak = s.flip(1).cummax(1).values.flip(1)
    peaks = F.max_pool1d(F.pad(s[:, None], (32, 32), mode="replicate"), 33, stride=1)[:, 0]
    depth = torch.minimum(peaks[:, :-32], peaks[:, 32:]) - s
    means = F.avg_pool1d(F.pad(s[:, None], (24, 24), mode="replicate"), 17, stride=1)[:, 0]
    before, after = means[:, :-32], means[:, 32:]
    channels = torch.stack((s[:, :8].mean(1, keepdim=True) - s,
                            s[:, -16:].mean(1, keepdim=True) - s,
                            s - left_floor, right_peak - s, depth,
                            before - s, after - s, before + after - 2*s), dim=1)
    return torch.asinh(channels / 0.2)


class PhysicalContext(nn.Module):
    """Add information about the force drop and recovery to the contact model."""

    def __init__(self, core):
        """Match the extra force measurements to the spacing of the model features."""
        super().__init__()
        self.core = core
        stride = core.branches[0].stride[0]
        self.extra = nn.Conv1d(8, core.width, 3, stride=stride, padding=(3-stride)//2, bias=False)

    @property
    def position(self):
        """Return the sample positions used by the underlying network."""
        return self.core.position

    def forward(self, force):
        """Combine the force measurements with the learned features to score each sample."""
        net = self.core
        channels = net.channels(force)
        stem = torch.cat([branch(channels) for branch in net.branches], dim=1)
        s = F.conv1d(F.pad(force[:, None], (6, 6), mode="replicate"), net.kernel)[:, 0]
        features = stem + self.extra(retract_features(s))
        return net.head(net.blocks(features)).transpose(1, 2).reshape(len(force), N_POINTS)


def build_model(spec):
    """Build the selected network with the settings for this trial."""
    kind, width = spec["kind"], spec["width"]
    net = search_models.build_model("tcn" if kind == "unet" else kind, width)
    if kind == "unet":
        net.blocks = UNetBlocks(width)
    for layer in net.modules():
        if isinstance(layer, (nn.Dropout1d, nn.Dropout)):
            layer.p = spec["dropout"]
        elif isinstance(layer, nn.MultiheadAttention):
            layer.dropout = spec["dropout"]
    return PhysicalContext(net) if spec["physics"] else net


def targets(cdf, smoothing, tail):
    """Smooth each annotation and optionally penalize predictions far from every marked point."""
    if smoothing <= 0 or tail < 0:
        raise ValueError("Expected positive smoothing and nonnegative tail weight")
    t = torch.arange(N_POINTS, device=cdf.device)
    votes = torch.diff(cdf, dim=1, prepend=torch.zeros_like(cdf[:, :1]))
    kernel = torch.softmax(-0.5 * ((t[:, None] - t) / smoothing).square(), dim=1)
    density = votes @ kernel
    if not tail:
        return density, None
    left = torch.where(votes > 0, t, -N_POINTS).cummax(1).values
    right = torch.where(votes > 0, t, 2*N_POINTS).flip(1).cummin(1).values.flip(1)
    d = torch.minimum(t - left, right - t)
    cost = 0.25*(d > 5) + 0.75*(d > 10) + 1.5*(d > 30) + 0.015*(d - 30).clamp_min(0)
    return density, tail * cost


def _check_deadline(deadline):
    """Stop training if the time allotted for the search has run out."""
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("Architecture search deadline reached during training")


def fit(force, target, *, spec, device, seed, deadline=None, history=None):
    """Train one network on the annotated curves using the selected noise settings."""
    _check_deadline(deadline)
    if (force.ndim != 2 or force.shape != target.shape or force.shape[1] != N_POINTS
            or len(force) < 1 or spec["epochs"] < 1 or spec["batch_size"] < 1):
        raise ValueError("Expected matching nonempty 306-point batches and positive epochs")
    start = perf_counter()
    torch.manual_seed(seed)
    net = build_model(spec).to(device)
    x = torch.as_tensor(force, dtype=torch.float32, device=device)
    y = torch.as_tensor(target, dtype=torch.float32, device=device)
    density, cost = targets(y, spec["smoothing"], spec["tail"])
    lr, epochs = spec["learning_rate"], spec["epochs"]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr/12)
    noise = spec["noise"]
    for epoch in range(epochs):
        running = torch.zeros((), device=device)
        for rows in torch.randperm(len(x), device=device).split(spec["batch_size"]):
            _check_deadline(deadline)
            batch = x[rows]
            if noise:
                noisy = rescnn.augment(batch)
                batch = noisy if noise == 1 else torch.lerp(batch, noisy, noise)
            logits = net(batch)
            probabilities = logits.softmax(1)
            crps = (probabilities.cumsum(1) - y[rows]).square().sum(1).mean()
            loss = F.cross_entropy(logits, density[rows]) + spec["crps"] * crps
            if cost is not None:
                loss = loss + (probabilities * cost[rows]).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.detach() * len(rows)
        avg = running.item() / len(x)
        if not math.isfinite(avg):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}")
        _check_deadline(deadline)
        if history is not None:
            history.append(dict(step=epoch+1, loss=avg, learning_rate=opt.param_groups[0]["lr"],
                                elapsed_seconds=perf_counter()-start))
        schedule.step()
    return net.eval()


def save(models, path, spec):
    """Save the model settings and the weights from each training run."""
    if not models:
        raise ValueError("Cannot save an empty ensemble")
    states = [{k: v.detach().cpu() for k, v in model.state_dict().items()} for model in models]
    torch.save(dict(spec=spec, states=states), path)


def load(path, device):
    """Rebuild the trained networks from the saved settings and weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    models = []
    for state in checkpoint["states"]:
        net = build_model(checkpoint["spec"])
        net.load_state_dict(state)
        models.append(net.to(device).eval())
    if not models:
        raise ValueError("Empty model checkpoint")
    return models
