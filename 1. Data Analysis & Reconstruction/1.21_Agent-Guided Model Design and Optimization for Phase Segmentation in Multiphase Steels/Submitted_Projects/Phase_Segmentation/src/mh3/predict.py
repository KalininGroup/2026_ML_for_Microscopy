"""Load a trained model and segment SEM images into ferrite / martensite (T13).

A trained model is a folder (a run folder from the hub, or an unpacked weights
release) with two files:

    weights.pt     the model's state dict, as train.py saves it
    config.json    the menu settings it was trained with (arch, encoder, postprocess, ...)

Prediction does exactly what train.py does for the val images: grayscale in,
the same normalisation, argmax over the two classes, and the config's
post-processing. Images of any size work: they are padded to a multiple of 32
(what the U-Net encoders need) and the result is cropped back.

    from mh3.predict import load_model, predict, phase_fractions
    model, cfg = load_model("path/to/model_dir")
    labels = predict(model, cfg, image)          # HxW uint8, 0 ferrite / 1 martensite
    phase_fractions(labels)                      # {"ferrite": 0.71, "martensite": 0.29}
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mh3._deps import FERRITE, MARTENSITE
from mh3.config import validate_config
from mh3.train import MEAN, STD, build_model, closing

# Colours of the original dataset masks (Zenodo 11224127), so outputs look like the ground truth.
COLOURS = {FERRITE: (62, 38, 168), MARTENSITE: (20, 190, 184)}


def load_model(model_dir, device="cpu"):
    """Build the model from config.json and load weights.pt. Returns (model, config)."""
    with open(os.path.join(model_dir, "config.json")) as fh:
        cfg = validate_config(json.load(fh))
    model = build_model(cfg, pretrained=False)  # the weights file holds everything
    state = torch.load(os.path.join(model_dir, "weights.pt"), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg


def to_gray(image):
    """Accept a path, a PIL image or an array (HxW or HxWx3/4); return an HxW uint8 array."""
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("L"))
    image = np.asarray(image)
    if image.ndim == 3:
        image = np.asarray(Image.fromarray(image[..., :3].astype(np.uint8)).convert("L"))
    if image.dtype != np.uint8:
        raise ValueError(f"expected 8-bit image data, got {image.dtype}")
    return image


@torch.no_grad()
def predict(model, cfg, image):
    """Segment one image. Returns an HxW uint8 label map (0 ferrite, 1 martensite)."""
    gray = to_gray(image)
    h, w = gray.shape
    x = torch.from_numpy((gray.astype(np.float32) / 255.0 - MEAN) / STD)[None, None]
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    device = next(model.parameters()).device
    logits = model(x.to(device))[..., :h, :w]
    labels = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    if cfg.get("postprocess") == "closing":
        labels = closing(labels)
    return labels


def phase_fractions(labels):
    """Area fraction of each phase in a predicted label map."""
    n = labels.size
    return {"ferrite": float((labels == FERRITE).sum() / n),
            "martensite": float((labels == MARTENSITE).sum() / n)}


def colourise(labels):
    """Label map -> RGB image in the dataset's mask colours."""
    rgb = np.zeros(labels.shape + (3,), np.uint8)
    for cls, colour in COLOURS.items():
        rgb[labels == cls] = colour
    return rgb
