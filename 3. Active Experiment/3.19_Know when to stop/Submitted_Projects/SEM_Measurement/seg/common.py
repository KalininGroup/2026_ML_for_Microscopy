"""Common segmenter components: config, model, normalization, inference with ensemble+TTA."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parents[1]
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
WEIGHTS = ROOT / "weights"


def load_config(name="subset_v1"):
    return json.loads((ROOT / "seg" / "configs" / f"{name}.json").read_text())


def normalize(image):
    """Same as the starter: 1st/99th percentiles of the image itself (image only, no labels)."""
    a = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def build_model(cfg, pretrained=True):
    return smp.Unet(
        encoder_name=cfg["encoder"],
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,
        classes=1,
    )


def train_set_tag(specimens):
    """Canonical name of the training set, e.g. 'AsCast+Q980_0h_WC'."""
    return "+".join(sorted(specimens))


def member_paths(cfg_name, specimens, seeds):
    d = WEIGHTS / cfg_name / train_set_tag(specimens)
    return [d / f"seed{s}.pt" for s in seeds]


@dataclass
class SegResult:
    fraction: float           # fraction of the ensemble mean mask (prob>0.5)
    fraction_std: float       # standard deviation of the fraction across members (each with TTA)
    fraction_soft: float      # mean of the probability
    uncertain_px: float       # fraction of pixels with mean prob in [0.2, 0.8]
    member_fractions: list
    prob: np.ndarray          # mean prob. map (float16)
    member_std_map: np.ndarray  # per-pixel standard deviation across members (float16)

    def summary(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("prob", "member_std_map")}


class Ensemble:
    """Ensemble of U-Nets for a set of training specimens."""

    def __init__(self, cfg_name, specimens, device="cuda"):
        self.cfg = load_config(cfg_name)
        self.specimens = tuple(sorted(specimens))
        self.device = device
        self.models = []
        for p in member_paths(cfg_name, specimens, self.cfg["seeds"]):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            assert set(ck["train_specimens"]) == set(self.specimens), p
            m = build_model(self.cfg, pretrained=False)
            m.load_state_dict(ck["state_dict"])
            self.models.append(m.to(device).eval())

    batched = False  # True: the 8 TTA transforms in one batch (square inputs only)

    @torch.no_grad()
    def _member_prob(self, model, x):
        """Dihedral TTA (8 transforms), returns mean prob."""
        if self.batched and x.shape[2] == x.shape[3]:
            ts = [torch.flip(torch.rot90(x, k, (2, 3)), (3,)) if f else torch.rot90(x, k, (2, 3))
                  for k in range(4) for f in (False, True)]
            with torch.autocast("cuda", dtype=torch.float16):
                ys = torch.sigmoid(model(torch.cat(ts)).float())
            acc = torch.zeros_like(x)
            for i, (k, f) in enumerate([(k, f) for k in range(4) for f in (False, True)]):
                y = ys[i:i + 1]
                if f:
                    y = torch.flip(y, (3,))
                acc += torch.rot90(y, -k, (2, 3))
            return acc / 8
        acc = torch.zeros_like(x)
        n = 0
        for k in range(4):
            for flip in (False, True):
                t = torch.rot90(x, k, (2, 3))
                if flip:
                    t = torch.flip(t, (3,))
                with torch.autocast("cuda", dtype=torch.float16):
                    y = torch.sigmoid(model(t).float())
                if flip:
                    y = torch.flip(y, (3,))
                acc += torch.rot90(y, -k, (2, 3))
                n += 1
        return acc / n

    def predict(self, image) -> SegResult:
        a = normalize(image)
        h, w = a.shape
        ph, pw = (-h) % 32, (-w) % 32
        a = np.pad(a, ((0, ph), (0, pw)), mode="reflect")
        x = torch.from_numpy(a)[None, None].to(self.device)
        probs = [self._member_prob(m, x)[0, 0, :h, :w].cpu().numpy() for m in self.models]
        probs = np.stack(probs)
        mean = probs.mean(0)
        member_fracs = [float((p > 0.5).mean()) for p in probs]
        return SegResult(
            fraction=float((mean > 0.5).mean()),
            fraction_std=float(np.std(member_fracs, ddof=1)) if len(probs) > 1 else 0.0,
            fraction_soft=float(mean.mean()),
            uncertain_px=float(((mean > 0.2) & (mean < 0.8)).mean()),
            member_fractions=member_fracs,
            prob=mean.astype(np.float16),
            member_std_map=probs.std(0).astype(np.float16),
        )
