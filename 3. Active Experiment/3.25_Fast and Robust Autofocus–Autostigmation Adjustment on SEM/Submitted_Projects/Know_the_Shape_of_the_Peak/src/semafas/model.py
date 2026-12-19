"""Set regressor: from the images acquired so far and their known lattice displacements,
predict how far the current setting is from the optimum, per axis (focus, stigmator X, Y).

Why a set and not one image: the lattice step is 8 to 180 DAC units depending on the volume, so
one image cannot say how many lattice steps away the optimum is, and under- and over-focus look
alike. Two or more images at known displacements fix both the scale and the sign.
"""

from __future__ import annotations

import torch
from torch import nn

MAX_OFFSET = 7  # classes -7..7 per axis (largest volume is +-5, plus the open-world margin of 2)
N_CLASSES = 2 * MAX_OFFSET + 1


class Encoder(nn.Module):
    def __init__(self, width: int = 32, out: int = 256):
        super().__init__()
        chans = [1, width, width * 2, width * 4, width * 6, width * 8]
        layers: list[nn.Module] = []
        for cin, cout in zip(chans[:-1], chans[1:], strict=True):
            layers += [nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                       nn.Conv2d(cout, cout, 3, stride=2, padding=1), nn.GroupNorm(8, cout), nn.SiLU()]
        self.features = nn.Sequential(*layers)
        self.project = nn.Linear(2 * chans[-1], out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return self.project(torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1))


class SetRegressor(nn.Module):
    def __init__(self, dim: int = 256, layers: int = 3, heads: int = 4):
        super().__init__()
        self.encoder = Encoder(out=dim)
        self.position = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim))
        block = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.0, batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(block, layers)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 3 * N_CLASSES))

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """images [n, 1, H, W] in 0..1 -> [n, dim]."""
        return self.encoder(images)

    def fuse(self, emb: torch.Tensor, rel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """emb [b, k, dim]; rel [b, k, 3] displacement of each image from the current one (slot 0);
        mask [b, k] True where a slot is filled. Returns logits [b, 3, N_CLASSES]."""
        is_current = torch.zeros_like(rel[..., :1])
        is_current[:, 0] = 1.0
        tokens = emb + self.position(torch.cat([rel / 4.0, is_current], dim=-1))
        mixed = self.mixer(tokens, src_key_padding_mask=~mask)
        return self.head(mixed[:, 0]).view(-1, 3, N_CLASSES)

    def forward(self, images: torch.Tensor, rel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, k = mask.shape
        emb = self.embed(images.flatten(0, 1)).view(b, k, -1)
        return self.fuse(emb, rel, mask)


def offsets_from_logits(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Most likely offset per axis [b, 3] (lattice steps from the optimum) and its probability [b, 3]."""
    prob = logits.softmax(dim=-1)
    best = prob.argmax(dim=-1)
    return best - MAX_OFFSET, prob.gather(-1, best[..., None])[..., 0]
