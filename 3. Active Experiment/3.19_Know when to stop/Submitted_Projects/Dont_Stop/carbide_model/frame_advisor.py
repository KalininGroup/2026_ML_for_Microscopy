"""Estimate what adding frames would do for a carbide segmentation.

    from frame_advisor import advise
    for option in advise({"bse_low": image}, prob):
        print(option)

Give it the frames you have and the probability map that carbide_predictor.predict() made
from them. It returns the entropy and folded mean to expect for every combination that adds
one, two or three of the missing frames, without needing those frames. From 1000 it predicts
1001 ... 1111, from 1010 it predicts 1011, 1110 and 1111, and so on. Codes give the frames
in the order bse_low, bse_high, se_low, se_high.

Keep frame_advisor.pt, carbide_predictor.py, carbide_unet_v2.pt, entropy_mask.py and
folded_mean.py next to this file. Needs torch and numpy.
The estimates are for the U-Net in carbide_unet_v2.pt, learned from synthetic images.
"""
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carbide_predictor import VIEWS, normalize, predict
from entropy_mask import entropy_mask
from folded_mean import folded_mean

WEIGHTS = Path(__file__).resolve().with_name("frame_advisor.pt")
TARGETS = ["entropy", "folded_mean", "dice"]    # the network predicts the change in each
SIZE = 512
COMBINATIONS = ["1" + "".join(bits) for bits in product("01", repeat=3)][1:]


def reachable(have):
    """Combinations that contain all frames of `have` and at least one more."""
    return [c for c in COMBINATIONS if c != have and all(x <= y for x, y in zip(have, c))]


def folded_after(now, change, log_folded):
    """Folded mean after a predicted change. With log_folded the change is in log(folded mean)."""
    if log_folded:
        return ((now + 1e-4) * change.exp() - 1e-4).clamp(0, 0.5)
    return (now + change).clamp(0, 0.5)


class FrameAdvisor(nn.Module):
    """Small CNN: frames + probability map -> change in each target for each combination."""

    def __init__(self, width=24, options=len(COMBINATIONS)):
        super().__init__()
        self.shape = (-1, options, len(TARGETS))
        layers, channels = [], 2 * len(VIEWS) + 2
        for out in (width, 2 * width, 4 * width, 4 * width, 8 * width):
            layers += [
                nn.Conv2d(channels, out, 3, stride=2, padding=1), nn.GroupNorm(4, out), nn.ReLU(),
                nn.Conv2d(out, out, 3, padding=1), nn.GroupNorm(4, out), nn.ReLU(),
            ]
            channels = out
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(2 * channels + len(VIEWS) + 3, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, options * len(TARGETS)),
        )
        # Typical size of each change, so that the targets count equally in training.
        self.register_buffer("mean", torch.zeros(options, len(TARGETS)))
        self.register_buffer("std", torch.ones(options, len(TARGETS)))

    def forward(self, frames, mask, prob, current):
        """frames B4HW (missing ones ignored), mask B4, prob B1HW, current B2 (entropy, folded mean)."""
        m = mask[:, :, None, None].expand_as(frames)
        x = self.encoder(torch.cat([frames * m, m, prob, 2 * torch.minimum(prob, 1 - prob)], 1))
        pooled = torch.cat([x.mean((2, 3)), x.std((2, 3))], 1)
        numbers = torch.cat([mask, current, prob.mean((2, 3))], 1)
        return self.head(torch.cat([pooled, numbers], 1)).view(self.shape)

    def change(self, *inputs):
        """Predicted change in the original units."""
        return self(*inputs) * self.std + self.mean


def load_advisor(weights=WEIGHTS, device=None):
    """Network and the coverage it was trained for. Reloaded only if the file changes."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return _load(str(weights), str(device), Path(weights).stat().st_mtime_ns)


@lru_cache(maxsize=None)
def _load(weights, device, modified):
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    model = FrameAdvisor(checkpoint["width"])
    model.load_state_dict(checkpoint["state"])
    model.log_folded = checkpoint["log_folded"]
    return model.to(device).eval(), checkpoint["coverage"]


def prepare_inputs(images, prob, coverage, device):
    """Network inputs, and the current entropy and folded mean."""
    if prob is None:
        prob = predict(images, device=device)
    prob = np.asarray(prob, dtype=np.float32)
    unknown = set(images) - set(VIEWS)
    if unknown or "bse_low" not in images:
        raise ValueError(f"images must contain bse_low and only names from {VIEWS}")
    if any(np.shape(image) != prob.shape for image in images.values()):
        raise ValueError("The frames and the probability map must have the same shape")
    if prob.min() < 0 or prob.max() > 1:
        raise ValueError("prob must contain only values between 0 and 1")

    scale = SIZE / min(prob.shape)
    small = tuple(round(side * scale) for side in prob.shape)

    def prepare(stack):
        x = torch.from_numpy(np.stack(stack))[None].to(device)
        return F.interpolate(x, size=small, mode="bilinear", align_corners=False)

    frames = prepare([normalize(images[v]) if v in images else np.zeros_like(prob) for v in VIEWS])
    prob = prepare([prob]).clamp(0, 1)
    array = prob[0, 0].cpu().numpy()
    entropy, folded = entropy_mask(array, coverage), folded_mean(array, coverage)
    mask = torch.tensor([[float(v in images) for v in VIEWS]], device=device)
    current = torch.tensor([[entropy, folded]], dtype=torch.float32, device=device)
    return (frames, mask, prob, current), entropy, folded


@torch.no_grad()
def advise(images, prob=None, weights=WEIGHTS, device=None):
    """Expected result of adding each possible set of missing frames.

    Parameters
    ----------
    images : dict
        Frame name -> 2D array, as for carbide_predictor.predict(). "bse_low" is required.
    prob : 2D array, optional
        Probability map predicted from exactly these frames. Computed if left out.

    Returns
    -------
    List of dicts, one per combination, sorted by expected folded mean (smallest first):
        combination           code after adding the frames, e.g. "1011"
        frames                tuple of the frames to add
        entropy               expected normalized histogram entropy afterwards
        folded_mean           expected folded mean afterwards
        entropy_change        difference from the current map (negative = more certain)
        folded_mean_change    same for the folded mean
        dice_gain             expected change in Dice (positive = better segmentation)
    The list is empty when all four frames are already there.
    """
    model, coverage = load_advisor(weights, device)
    inputs, entropy, folded = prepare_inputs(images, prob, coverage, next(model.parameters()).device)
    change = model.change(*inputs)[0].cpu()
    new_folded = folded_after(folded, change[:, 1], model.log_folded)

    have = "".join("1" if v in images else "0" for v in VIEWS)
    options = []
    for i, code in enumerate(COMBINATIONS):
        if code not in reachable(have):
            continue
        new_entropy = min(max(entropy + change[i, 0].item(), 0.0), 1.0)
        options.append({
            "combination": code,
            "frames": tuple(v for v, used in zip(VIEWS, code) if used == "1" and v not in images),
            "entropy": new_entropy, "folded_mean": new_folded[i].item(),
            "entropy_change": new_entropy - entropy,
            "folded_mean_change": new_folded[i].item() - folded,
            "dice_gain": change[i, 2].item(),
        })
    return sorted(options, key=lambda o: o["folded_mean"])
