"""Second version: the network may not see a specimen's own spectrum, only how it changes between images, in a few coarse bands, so it cannot
recognise training specimens. And it must look at the neighbours before it stops. python belief2.py FOLD STEPS SEED VARIANT
VARIANT: bands (4 rings x 6 directions), lite (2 rings x 6 directions, smaller network), sharp (one sharpness number only)."""
import json, sys, time
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
import belief as B
from belief import Belief, DEV, G, NF, VOL, NR, R0, load, features, rollout_loss

FACES = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], device=DEV)
EDGES = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) == 2], device=DEV)


class Relative(Belief):
    def __init__(self, kind):
        d = dict(bands=128, lite=64, sharp=64)[kind]; layers = dict(bands=3, lite=2, sharp=2)[kind]
        super().__init__(d - d % 6, layers, 24); self.kind, self.rings = kind, dict(bands=4, lite=2, sharp=1)[kind]
        self.y = nn.Linear(self.rings * NF // (NR - R0), d - d % 6)

    def forward(self, y, n, s, p):
        b, t = s.shape; r = torch.arange(b, device=s.device); z = y.unflatten(-1, (NR - R0, -1)); e = z.exp()
        # excess over the noise floor, averaged in coarse rings (the first two thirds of the frequencies carry signal)
        ex = (e - n[..., None, None].exp()).clamp(min=0)[:, :, :12]; ex = ex.unflatten(2, (self.rings, -1)).mean(3).flatten(2); c = (ex + .05 * n.exp()[..., None]).log()
        i = s.argmax(1); rel = c - c[r, i][:, None]
        if self.kind == "sharp": rel = rel * 0
        d = p - p[r, i][:, None]; k = (d.clamp(-G, G) + G).long()
        q = torch.cat([F.one_hot(k, 13).flatten(-2).float(), d.float().abs().sum(-1, keepdim=True) / 6, (s - s[r, i][:, None])[..., None], ((s - n.min(1).values[:, None]) / 2)[..., None]], -1)
        x = self.enc(torch.cat([self.cls.expand(b, 1, -1), self.y(rel) + self.p(q)], 1))[:, 0]
        a = self.out(self.n(x)).view(b, 3, self.rank, 13).float(); a = torch.cat([a[:, :, :3] * 4, a[:, :, 3:] * 1.5], 2)
        o = a[:, :, :3].sum(2); z = torch.einsum("bri,brj,brk->bijk", a[:, 0, 3:], a[:, 1, 3:], a[:, 2, 3:]) + o[:, 0, :, None, None] + o[:, 1, None, :, None] + o[:, 2, None, None, :]
        beat = torch.zeros_like(z); ins = (d.abs() <= G).all(-1) & (d != 0).any(-1); bi, ti = ins.nonzero(as_tuple=True); u = k[bi, ti]; beat[bi, u[:, 0], u[:, 1], u[:, 2]] = 1
        return z - 6 * beat, p[r, i]


@torch.no_grad()
def episodes(net, A, H, v, tau, look, cap=50):
    """As belief.episodes; look = neighbours of the sharpest image that must have been seen before stopping (0, 6 or 18)."""
    h = int(H[v]); r = torch.arange(-h, h + 1, device=DEV); o = torch.cartesian_prod(r, r, r); b = len(o); pos = torch.zeros_like(o); ids = torch.arange(b, device=DEV)
    steps = torch.zeros(b, dtype=torch.long, device=DEV); dist = torch.full((b,), 98, device=DEV); hist = []
    nb = torch.cat([FACES, EDGES])[:look]; nbi = ((nb + G) * torch.tensor([169, 13, 1], device=DEV)).sum(-1)
    for t in range(cap):
        d = o[ids] + pos; left = (d.abs() > h + 2).any(-1); dist[ids[left]] = 99; steps[ids[left]] = t + 1
        ids, pos, d = ids[~left], pos[~left], d[~left]; hist = [tuple(q[~left] for q in e) for e in hist]
        if not len(ids): break
        hist.append((*features(A[v, d[:, 0] + 7, d[:, 1] + 7, d[:, 2] + 7]), pos)); P = torch.stack([e[3] for e in hist], 1)
        z, best = net(*[torch.stack(q, 1) for q in zip(*hist)]); p = z.flatten(1).softmax(1); here = p[:, 1098].clone()
        seen = torch.zeros_like(p, dtype=torch.bool); dd = P - best[:, None]; ok = (dd.abs() <= G).all(-1); bi, ti = ok.nonzero(as_tuple=True); seen[bi, ((dd[bi, ti] + G) * torch.tensor([169, 13, 1], device=DEV)).sum(-1)] = True
        todo = (~seen[:, nbi]) if look else torch.zeros(len(ids), 1, dtype=torch.bool, device=DEV)
        extra = (best != pos).any(-1).long(); sure = here > tau; stop = (sure & ~todo.any(1)) | (t + 1 + extra >= cap)
        steps[ids[stop]] = t + 1 + extra[stop]; dist[ids[stop]] = (o[ids] + best).abs().sum(-1)[stop]
        inside = F.avg_pool3d(p.view(-1, 1, 13, 13, 13), 11, 1, 5, count_include_pad=True).flatten(1) * 1331     # chance that the optimum is within 5 steps
        w = torch.where(seen, 0, p * inside.clamp(max=1) ** 4); m = w.argmax(1)
        if look:
            c = torch.where(todo, p[:, nbi] + 1e-9, -1.); m = torch.where(sure, nbi[c.argmax(1)], m)
        q = best + torch.stack([m // 169, m // 13 % 13, m % 13], 1) - G; k = ~stop; ids, pos = ids[k], q[k]; hist = [tuple(a[k] for a in e) for e in hist]
        if not len(ids): break
    return steps.cpu().numpy(), dist.cpu().numpy()


def report(net, A, H, vols, plan):
    net.eval(); out = {}
    for tau, look in plan:
        n, d = (np.concatenate(q) for q in zip(*[episodes(net, A, H, int(v), tau, look) for v in vols]))
        out[f"{tau}/{look}"] = [float((d == 0).mean()), float(n.mean()), float((d <= 1).mean()), float((d == 99).mean()), len(n)]
    net.train(); return out


if __name__ == "__main__":
    fold, steps, seed = map(int, sys.argv[1:4]); kind = sys.argv[4]; torch.manual_seed(seed); torch.backends.cuda.matmul.allow_tf32 = True
    days = len(sys.argv) > 5; tag = f"days{seed}_" if days else ""                           # fifth argument: leave one acquisition day out
    f = [q for q in json.load(open("folds_days.json" if days else "../../ext/SEM-FASTGym/configs/folds_cv5.json"))["folds"] if q["fold"] == fold][0]
    A, H = load(); va = [VOL.index(v) for v in f["val"]]; tr = torch.tensor([i for i in range(40) if i not in va], device=DEV)
    noise = torch.stack([features(A[i][tuple(torch.cartesian_prod(*[torch.arange(5 - int(H[i]), 10 + int(H[i]), device=DEV)] * 3).T)])[1].exp().quantile(.02) * .97 for i in range(40)])
    if kind == "old": net = Belief().to(DEV); net.load_state_dict(torch.load(f"../../outputs/3.25/belief_a_f{fold}_s0.pt", map_location=DEV)); steps = 0
    else: net = Relative(kind).to(DEV)
    if steps:
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05); t0 = time.time()
    for it in range(1, steps + 1):
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"): loss, hit = rollout_loss(net, A, H, tr, 512, int(torch.randint(6, 14, ())), noise)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if it % (steps // 5) == 0 and it < steps: print(kind, "fold", fold, "it", it, f"{time.time()-t0:.0f}s loss {loss:.3f}", {k: np.round(v[:4], 3).tolist() for k, v in report(net, A, H, va, [(.5, 6)]).items()}, flush=True)
    r = report(net, A, H, va, [(t, l) for l in (0, 6, 18) for t in (.15, .3, .5, .7)]); json.dump(r, open(f"../../outputs/3.25/belief2_{tag}{kind}_f{fold}.json", "w")); steps and torch.save(net.state_dict(), f"../../outputs/3.25/belief2_{tag}{kind}_f{fold}.pt")
    print(kind, "fold", fold, "DONE", {k: np.round(v[:4], 2).tolist() for k, v in r.items()}, flush=True)
    if days: print("VOL", seed, " ".join(f"{VOL[int(v)][4:]}:{q['0.3/6'][0]:.2f}/{q['0.3/6'][1]:.0f}" for v in va for q in [report(net, A, H, [v], [(.3, 6)])]), flush=True)
