"""Compare our GPU simulator with TEM-view on practice seeds (same film, same aberrations), and time it."""
import sys, time
import numpy as np, torch
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/kit")
import temview_kit as tk
from ronch_sim import Ronchigram, N, DX, UNIT

def mulberry(a, n):
    a = (a + 0x6D2B79F5 * np.arange(1, n + 1, dtype=np.uint64)).astype(np.uint32)
    with np.errstate(over="ignore"):
        t = (a ^ (a >> 15)) * (a | np.uint32(1))
        t = (t + (t ^ (t >> 7)) * (t | np.uint32(61))) ^ t
    return (t ^ (t >> 14)).astype(np.float64) / 4294967296

def temview_film():
    from scipy.ndimage import convolve1d
    s = .75 / DX; R = int(np.ceil(3 * s)); k = np.exp(-.5 * np.arange(-R, R + 1) ** 2 / s**2); k /= k.sum()
    a = mulberry(99, N * N).reshape(N, N) - .5
    a = convolve1d(convolve1d(a, k, axis=1, mode="wrap"), k, axis=0, mode="wrap"); a -= a.mean()
    return a * .45 / np.sqrt((a**2).mean())

m = tk.connect(); m.set(kV=200); sim = Ronchigram(); film = torch.tensor(temview_film(), dtype=torch.float32, device="cuda")[None]
for s in (101, 102, 103):
    m.challenge("corrector-ronch", seed=s); h = m.reveal()["hidden"]["mis"]; a = m.acquire().arrays["pattern"]; sc = m.score()
    p = torch.tensor([h["df"], h["C3"], *h["A1"], *h["B2"], *h["A2"], *h["A3"]], dtype=torch.float32, device="cuda")[None]
    b = sim(p, film)[0].cpu().numpy(); M = sim.mask.cpu().numpy()
    print(s, "correlation %.5f" % np.corrcoef(a[M], b[M])[0, 1], "ratio %.4f" % (a[M].mean() / b[M].mean()),
          "units", (p.cpu() * UNIT).abs().numpy().round(1)[0][:2], sc["phase_C1"], sc["phase_C3"])
b = 48
for _ in range(2): sim(p.expand(b, 10), sim.film(b))
torch.cuda.synchronize(); t = time.time()
for _ in range(20): sim(p.expand(b, 10), sim.film(b))
torch.cuda.synchronize(); print("images/s", round(20 * b / (time.time() - t)), "GB", torch.cuda.max_memory_allocated() / 1e9)
