"""Loss cross-sections along single parameters (others at truth), for several loss designs. Synthetic truth from seed 1's hidden terms."""
import numpy as np, torch
import tmodel as M, fit_poc as F
import temview_kit as tk
from basin import TOL

m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=1)
tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)


def blur(img, s):
    if s == 0:
        return img
    k = torch.fft.fftfreq(img.shape[-1]).to(torch.float64)
    g = torch.exp(-2 * (np.pi * s) ** 2 * (k[None, :] ** 2 + k[:, None] ** 2))
    return torch.fft.ifft2(torch.fft.fft2(img) * g).real


def loss(x, obs_sets, s):
    l = 0
    for off, obs in obs_sets:
        d = blur(M.forward(x + off)[0], s) - blur(obs, s)
        l = l + (d ** 2).sum()
    return l.item()


offs = {"single": [torch.zeros(10)],
        "+defocus": [torch.zeros(10), torch.tensor([-300., 0, 0, 0, 0, 0, 0, 0, 0, 0]), torch.tensor([300., 0, 0, 0, 0, 0, 0, 0, 0, 0])]}
for name, ol in offs.items():
    obs_sets = [(o.double(), M.forward(tv + o.double())[0]) for o in ol]
    for pname, idx in (("B2x", 6), ("A2x", 4), ("C3", 1), ("A1x", 2), ("C1", 0)):
        for s in (0, 3, 8):
            vals = []
            for u in (-100, -50, -25, -10, -5, -2, 0, 2, 5, 10, 25, 50, 100):
                x = tv.clone(); x[idx] += u * TOL[idx]
                vals.append(loss(x[None], obs_sets, s))
            v = np.array(vals); v = v / v.max()
            print(f"{name:9s} {pname:4s} blur {s}: ", " ".join(f"{a:5.2f}" for a in v), flush=True)
