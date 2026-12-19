"""Track T: can the same backbone memorise / learn WHERE the second apex is, asked as a classification over offsets (nm)?"""
import sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from copilot.learned import data
from copilot.learned.tipnet import TipNetDense
from t4_double_only import load
BIN = 5.0; NY, NX = 19, 31                       # offsets -45..45 (slow) x -75..75 nm (fast), 5 nm bins

class Net(TipNetDense):
    def __init__(self):
        super().__init__(); self.pos = nn.Linear(384, NY * NX)
        for m in (self.dense_in, self.dense): m.requires_grad_(False)
    def forward(self, x, px):
        return self.pos(super(TipNetDense, self).forward(x, px)["_trunk"]).float()

def target(d):
    ix = (d["tip"][:, 5] / BIN).round().long() + NX // 2; iy = (d["tip"][:, 6] / BIN).round().long() + NY // 2
    assert (ix >= 0).all() and (ix < NX).all() and (iy >= 0).all() and (iy < NY).all()
    return iy * NX + ix

@torch.no_grad()
def test(net, d, t):
    p = []
    for i in range(0, len(t), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16): p.append(net(d["x"][i:i+64].float(), d["pixel"][i:i+64]))
    p = torch.cat(p); a = p.argmax(1)
    off = torch.maximum((a // NX - t // NX).abs(), (a % NX - t % NX).abs())
    mir = torch.maximum((a // NX + t // NX - NY + 1).abs(), (a % NX + t % NX - NX + 1).abs())
    return f"CE {F.cross_entropy(p, t):.2f}, within 1 bin {(off <= 1).float().mean():.0%}, at the mirrored place {(mir <= 1).float().mean():.0%}"

def run(label, tr, te, steps, lr=3e-4):
    torch.manual_seed(0); net = Net().cuda(); t = target(tr); u = target(te) if te else None
    c = torch.bincount(t, minlength=NY * NX).float(); best = max(((torch.maximum((torch.arange(NY*NX).cuda() // NX - t[:, None] // NX).abs(), (torch.arange(NY*NX).cuda() % NX - t[:, None] % NX).abs()) <= 1).float().mean(0)).tolist())
    print(f"{label}: n {len(t)}, best single guess within 1 bin {best:.0%}, entropy of the positions {-(c[c>0]/c.sum()*(c[c>0]/c.sum()).log()).sum():.2f}", flush=True)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr, weight_decay=.05); t0 = time.time()
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)
    for s in range(steps + 1):
        if s % (steps // 5) == 0:
            print(f"{label} step {s} {time.time()-t0:.0f}s | train {test(net, {k: v[:400] for k, v in tr.items()}, t[:400])}" + (f" | unseen {test(net, te, u)}" if te else ""), flush=True)
        if te and s and s % (steps // 5) == 0:
            torch.save({"model": net.state_dict(), "step": s}, data.DATA / "learned" / "runs" / "t4_position.pt")
        if s == steps:
            print("finished", flush=True); break
        i = torch.randint(len(t), (32,)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16): out = net(tr["x"][i].float(), tr["pixel"][i])
        loss = F.cross_entropy(out, t[i]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()

if __name__ == "__main__":
    W = data.OUT; V = W.parent / "windows_v2"
    if "all" not in sys.argv:
        run("memorise 400, position", load(["train"], [W], 400), None, 2500)
    if "all" in sys.argv:
        run("double only, position", load(["train", "train_sparse"], [W, V], 14000), load(["tune", "tune_sparse"], [V, W], 1500, 1), 10000)
