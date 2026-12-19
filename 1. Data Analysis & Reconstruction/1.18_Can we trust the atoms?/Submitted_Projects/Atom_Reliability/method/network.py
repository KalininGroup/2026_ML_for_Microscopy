"""AtomDuo: two reduced Restormers (3.0 M parameters each) that see the same raw image.
One was trained to remove the noise, the other to paint an equal spot on every atom; both then learned on real
unlabelled frames not to redraw atoms erased by hand. Their outputs are normalised and averaged; the official finder reads the result."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .evidence import normalize
from .third_party.restormer_arch import Restormer

HERE = Path(__file__).resolve().parent.parent / "weights"
WEIGHTS = (HERE / "h_limpia.pt", HERE / "h_mapa.pt")      # denoiser, atom map
CONFIG = dict(inp_channels=1, out_channels=1, dim=24, num_blocks=[1, 2, 2, 3], num_refinement_blocks=1)


@lru_cache(maxsize=1)
def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = []
    for w in WEIGHTS:
        net = Restormer(**CONFIG)
        net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True)["state"])
        nets.append(net.eval().to(device))
    return nets, device


def denoise(image):
    nets, device = load()
    h, w = image.shape
    x = torch.tensor(np.pad(normalize(image), ((0, -h % 16), (0, -w % 16)), mode="reflect"), dtype=torch.float32, device=device)[None, None]
    with torch.no_grad():
        outs = [net(x)[0, 0].cpu().numpy().astype(float)[:h, :w] for net in nets]
    return np.mean([normalize(o) for o in outs], 0)
