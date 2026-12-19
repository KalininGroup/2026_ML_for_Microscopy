"""Single crystals with BeamNet: amplitudes from the network, fringes from the lattice geometry (with defects), then the lens."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hkgen as G  # noqa: E402
from beamnet import THMAX, BeamNet  # noqa: E402

DIR = Path(os.environ.get("HK_BEAMNET", str(Path(__file__).resolve().parent / "beamnet")))
_N = {}


class NetAmplitudes:
    """Stands in for hkgen.ZoneAmplitudes: the same question (thickness, tilt -> amplitudes), answered by the network."""

    def __init__(self, dom, kv, sigma, tmax):
        key = "%s_%s" % (dom.mat.name, "".join(str(v) for v in dom.zone))
        self.E = np.array(dom.mat.structure.zone_frame(dom.zone))
        if key not in _N:
            c = torch.load(DIR / (key + ".pt"), map_location="cpu", weights_only=False)
            net = BeamNet(c["nbeams"], **c.get("size", {}))
            net.load_state_dict(c["net"])
            tot = torch.nn.Sequential(torch.nn.Linear(3, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                                      torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 1))
            tot.load_state_dict(c["tot"])
            _N[key] = net.eval(), tot.eval(), np.c_[c["g"], np.zeros(len(c["g"]))], c["L"]
        self.net, self.tot, self.gz, self.L = _N[key]
        self.kp = np.hypot(self.gz[:, 0], self.gz[:, 1])

    @torch.no_grad()
    def amplitudes(self, t, tx, ty):
        t1 = torch.tensor(t, dtype=torch.float32)
        th = torch.tensor(np.stack([tx, ty], -1), dtype=torch.float32).clamp(-THMAX, THMAX)
        W, S = [], []
        for a in range(0, len(t1), 8192):
            q, h = t1[a:a + 8192].clamp(min=self.L), th[a:a + 8192]
            W.append(self.net(q[:, None], h)[:, 0].numpy())
            S.append(self.tot(torch.cat([q[:, None] / 80 - 1, h / THMAX], 1))[:, 0].numpy())
        W, S = np.concatenate(W), np.concatenate(S).astype(float)
        thin = t < self.L                                                   # below one period: towards vacuum
        if thin.any():
            f = np.clip(t[thin] / self.L, 0, 1)[:, None]
            v = np.zeros(W.shape[1], np.complex64)
            v[np.argmin(self.kp)] = 1
            W[thin] = v * (1 - f) + W[thin] * f
            S[thin] = 1 - f[:, 0] + S[thin] * f[:, 0]
        return W, S, np.arange(W.shape[1])


def use(on=True):
    """Switch hkgen's crystals to the network (or back to the scattering-matrix tables)."""
    if not hasattr(G, "_tables_class"):
        G._tables_class = G.ZoneAmplitudes
    G.ZoneAmplitudes = NetAmplitudes if on else G._tables_class
    G.CRYSTAL_GRID = 16 if on else 4                                        # the network is smooth: fewer nodes will do
