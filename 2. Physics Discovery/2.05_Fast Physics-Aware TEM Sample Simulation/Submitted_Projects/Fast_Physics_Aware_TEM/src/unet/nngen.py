"""The generator with trained networks, for both tracks: U-Net (particles, films) and BeamNet (single crystals)."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm3 import hrtem_desc as hd  # noqa: E402
import hkgen as G  # noqa: E402
import hkphys as P  # noqa: E402
import hkframe  # noqa: E402
import nnfeat as N  # noqa: E402
import nncrystal  # noqa: E402
from model import LensLayer, Surrogate  # noqa: E402

CKPT = os.environ.get("HK_CKPT", str(Path(__file__).resolve().parent / "unet.pt"))
PAD = 16                                                                    # camera pixels of overlap between patches, blended
_M = {}


def network():
    if not _M:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        c = torch.load(CKPT, map_location=dev)
        net = Surrogate(ch=tuple(c["ch"])).to(dev).eval()
        net.load_state_dict(c["ema"])
        _M.update(net=net, lens=LensLayer(pad=PAD).to(dev), dev=dev)
    return _M["net"], _M["lens"], _M["dev"]


@torch.no_grad()
def generate(desc, batch=4, whole=False):
    """1024 x 1024 image from 4 x 4 patches; neighbouring patches are blended over 2 PAD pixels. whole: the mesoscale wave
    comes from a single window of the frame (second track)."""
    from tem_twin3.multiscale import components as C
    if any(isinstance(c, (C.CrystalDomains, C.Polycrystal)) for c in hd._tem_for(desc).specimen.components):
        # single crystals: beam amplitudes from BeamNet; grains: the two-beam model itself, nothing to learn
        G.TEXTURE = "procedural"
        nncrystal.use(True)
        try:
            return hkframe.generate_frame(desc) if whole else G.generate(desc)
        finally:
            nncrystal.use(False)
    net, lens, dev = network()
    G.TEXTURE, G.TILE = "meso", 128.0 if whole else 64.0
    frame = N.FrameWave(desc) if whole else None
    n, p = desc["frame"]["n"], N.PATCH
    out, wsum = np.zeros((n + 2 * PAD, n + 2 * PAD)), np.zeros((n + 2 * PAD, n + 2 * PAD))
    r = np.clip((np.arange(p + 2 * PAD) + 0.5) / (2 * PAD), 0, 1)
    w = np.minimum(r, r[::-1])
    w = w[:, None] * w[None, :]
    pos = [(i, j) for i in range(0, n, p) for j in range(0, n, p)]
    df = float(desc["optics"]["defocus_nm"])
    for a in range(0, len(pos), batch):
        F = [N.features(desc, *q, frame=frame) for q in pos[a:a + batch]]
        x = torch.from_numpy(np.stack([f[0] for f in F])).to(dev)
        m = torch.from_numpy(np.stack([f[1] for f in F])).to(dev)
        im = lens(net(x, m), torch.full((len(F),), df, device=dev)).cpu().numpy()
        for (i, j), v in zip(pos[a:a + batch], im):
            out[i:i + p + 2 * PAD, j:j + p + 2 * PAD] += w * v
            wsum[i:i + p + 2 * PAD, j:j + p + 2 * PAD] += w
    G.TILE = 64.0
    s = slice(PAD, PAD + n)
    return (out[s, s] / wsum[s, s]).astype(np.float32)
