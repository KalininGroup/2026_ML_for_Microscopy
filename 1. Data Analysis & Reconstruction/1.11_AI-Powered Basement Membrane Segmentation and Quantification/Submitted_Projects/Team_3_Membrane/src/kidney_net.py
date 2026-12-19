"""The FPW-DL kidney basement-membrane network, rebuilt in PyTorch from its published Keras files.

Network and weights: https://github.com/najafian-lab/fpw-dl-v1 (MIT, Copyright (c) 2020 Najafian Lab)
"""

import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KIDNEY_DIR = Path(__file__).resolve().parents[1] / "models" / "kidney"
# Mean and standard deviation of the kidney training images, from model/dataprops.json.
MEAN, STD = 115.83621215820312, 42.81252670288086


def inbound(layer: dict) -> list[str]:
    """Names of the layers that feed into `layer`."""
    return [n[0] for n in layer["inbound_nodes"][0]] if layer["inbound_nodes"] else []


class KidneyNet(nn.Module):
    """Returns the logit of the membrane output. The slit output is dropped: lung has no slits."""

    def __init__(self, kidney_dir: Path = KIDNEY_DIR):
        super().__init__()
        config = json.loads((kidney_dir / "model.json").read_text())["config"]
        layers = {layer["name"]: layer for layer in config["layers"]}
        self.output = config["output_layers"][0][0]
        needed, stack = set(), [self.output]
        while stack:
            name = stack.pop()
            if name not in needed:
                needed.add(name)
                stack += inbound(layers[name])
        weighted = {"Conv2D", "Conv2DTranspose", "BatchNormalization"}
        self.weighted_layers = [layer["name"] for layer in config["layers"] if layer["class_name"] in weighted]
        self.plan, self.ops, channels = [], nn.ModuleDict(), {}
        for layer in config["layers"]:
            name, kind, c = layer["name"], layer["class_name"], layer["config"]
            if name not in needed:
                continue
            src = inbound(layer)
            width = sum(channels[s] for s in src) if src else 1
            if kind == "Conv2D":
                padding = 1 if c["kernel_size"][0] == 3 else 0
                op = nn.Conv2d(width, c["filters"], c["kernel_size"], c["strides"], padding)
            elif kind == "Conv2DTranspose":
                op = nn.ConvTranspose2d(width, c["filters"], 2, 2)
            elif kind == "BatchNormalization":
                op = nn.BatchNorm2d(width, eps=1e-3, momentum=0.01)
            else:
                op = None
            if op is not None:
                self.ops["n_" + name] = op
            channels[name] = c.get("filters", width)
            self.plan.append((name, kind, src, c))

    @torch.no_grad()
    def load_kidney_weights(self, kidney_dir: Path = KIDNEY_DIR) -> None:
        """Copy the published Keras weights into this network."""
        with h5py.File(kidney_dir / "weights.h5", "r") as h:
            # A few layers are named differently in the two files, so match them by order, as Keras does.
            saved = [name for name in h.attrs["layer_names"] if len(h[name].attrs["weight_names"])]
            groups = dict(zip(self.weighted_layers, saved, strict=True))
            for key, op in self.ops.items():
                group = h[groups[key.removeprefix("n_")]]
                arrays = [torch.from_numpy(group[name][()]) for name in group.attrs["weight_names"]]
                if isinstance(op, nn.BatchNorm2d):
                    targets = [op.weight, op.bias, op.running_mean, op.running_var]
                else:
                    targets = [op.weight, op.bias]
                    arrays[0] = arrays[0].permute(3, 2, 0, 1)
                for target, array in zip(targets, arrays, strict=True):
                    target.copy_(array)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = {}
        for name, kind, src, c in self.plan:
            if kind == "InputLayer":
                y = x
            elif kind == "Concatenate":
                y = torch.cat([out[s] for s in src], 1)
            elif kind == "MaxPooling2D":
                y = F.max_pool2d(out[src[0]], 2)
            else:
                y = out[src[0]]
                if kind == "Conv2D" and c["kernel_size"][0] == 2:  # Keras "same" pads right and bottom
                    y = F.pad(y, (0, 1, 0, 1))
                y = self.ops["n_" + name](y)
                if c.get("activation") == "relu":
                    y = F.relu(y)
            out[name] = y
        return out[self.output]


def normalize(image: np.ndarray) -> np.ndarray:
    """Apply the preprocessing that the kidney network was trained with to an image in [0, 1]."""
    image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    def peak(im: np.ndarray) -> float:
        """Average of the 20 most common grey values."""
        histogram = cv2.calcHist([im], [0], None, [256], [0, 256]).flatten()
        return np.mean(np.argsort(-histogram, kind="stable")[:20])

    gamma = 1 + np.clip((peak(image) - 120) / np.std(image), -0.2, 0.4)
    image = cv2.LUT(image, np.clip((np.arange(256) / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)[None])
    image = np.clip(image.astype(np.float32) + np.clip(120 - peak(image), -10, 10), 0, 255).astype(np.uint8)
    image = cv2.addWeighted(image, 1.0, cv2.GaussianBlur(image, (5, 5), 1), -0.1, 0)
    return ((image.astype(np.float32) - MEAN) / STD).astype(np.float32)
