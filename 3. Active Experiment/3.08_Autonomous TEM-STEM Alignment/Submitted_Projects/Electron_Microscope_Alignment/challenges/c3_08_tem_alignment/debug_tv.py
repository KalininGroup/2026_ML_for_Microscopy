"""Run the corrector on TEM-view practice seeds and compare the estimates with the revealed values (development only)."""
import sys, time, torch
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/kit")
import temview_kit as tk
import submission as sub
from ronch_sim import UNIT
from scenarios_score import phase_error
m = tk.connect(); m.set(kV=200); a, b = map(int, sys.argv[1].split("-"))
for s in range(a, b + 1):
    m.challenge("corrector-ronch", seed=s); h = m.reveal()["hidden"]["mis"]
    p = torch.tensor([h["df"], h["C3"], *h["A1"], *h["B2"], *h["A2"], *h["A3"]], dtype=torch.float32)
    log = []; t = time.time(); n, q, r = sub.corrector(m, log); sc = m.score()
    print(s, "score", sc["score"], "E net %.0f -> fit %.2f" % (phase_error(n[0].cpu() - p), phase_error(q.cpu() - p)), "net err", ((n[0].cpu() - p) * UNIT).round().int().tolist(), [(a, f"{b:.1e}") for a, b in log], f"{time.time()-t:.0f}s", flush=True)
