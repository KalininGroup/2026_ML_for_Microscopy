"""Belief network for focus and stigmation: python belief.py FOLD STEPS SEED [TAG]
Input: the images taken so far, each as a log-polar power spectrum plus its setting relative to the sharpest one.
Output: probability of every lattice setting (+-6 steps around the sharpest image) of being the optimum.
Trained on the 32 training volumes of the fold, on its own trajectories, with each specimen's spectrum randomly re-coloured:
P = S T + N, so (P - N) x gain + N is the same blur seen on another specimen."""
import json, math, sys, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from spectra import COUNT, NR, NA

R0, RB, RN, G = 5, (9, 13), 17, 6
DEV = "cuda" if torch.cuda.is_available() else "cpu"
VOL = [f"vol_{k:02d}" for k in range(1, 41)]
C = torch.tensor(COUNT.reshape(NR, NA), dtype=torch.float32)
NF = (NR - R0) * NA // 2


def load(folder="../../outputs/3.25/tables"):
    """All volumes on one 15^3 grid centred on the optimum; nothing outside the simulator's area is ever read."""
    A, H = torch.full((40, 15, 15, 15, NR * NA), 1e-3), []
    for i, v in enumerate(VOL):
        z = np.load(f"{folder}/{v}.npz"); h = int(z["half"][0]); m = h + 2; H.append(h)
        A[i, 7 - m:8 + m, 7 - m:8 + m, 7 - m:8 + m] = torch.from_numpy(z["P"])
    return A.to(DEV), torch.tensor(H, device=DEV)


def features(P):
    """(..., NR*NA) -> log powers in 6 directions, log noise floor, log sharpness."""
    c = C.to(P.device); p = P.unflatten(-1, (NR, NA))
    q = (p * c)[..., R0:, :]; w = c[R0:]
    y = ((q[..., ::2] + q[..., 1::2]) / (w[..., ::2] + w[..., 1::2])).log().flatten(-2)
    n = ((p[..., RN, :] * c[RN]).sum(-1) / c[RN].sum()).log()
    s = ((p[..., RB[0]:RB[1], :] * c[RB[0]:RB[1]]).sum((-1, -2)) / c[RB[0]:RB[1]].sum()).log()
    return y, n, s


class Belief(nn.Module):
    def __init__(self, d=192, layers=4, rank=48):
        super().__init__()
        self.y = nn.Linear(2 * NF, d); self.p = nn.Sequential(nn.Linear(3 * 13 + 3, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Parameter(torch.zeros(d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 3 * d, .05, "gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.n = nn.LayerNorm(d); self.out = nn.Linear(d, rank * 3 * (2 * G + 1)); self.rank = rank
        nn.init.normal_(self.out.weight, 0, .02)

    def forward(self, y, n, s, p):
        """y (b, t, NF), n, s (b, t), p (b, t, 3) settings -> logits (b, 13, 13, 13) around the sharpest image."""
        b, t = s.shape; i = s.argmax(1); r = torch.arange(b, device=s.device)
        d = p - p[r, i][:, None]
        ref = n.min(1).values[:, None, None]
        own = (y - ref - 1.5) / 1.5; rel = (y - y[r, i][:, None])
        k = (d.clamp(-G, G) + G).long()
        e = torch.cat([F.one_hot(k, 13).flatten(-2).float(), d.float().abs().sum(-1, keepdim=True) / 6, (s - s[r, i][:, None])[..., None], (s - ref[..., 0])[..., None] / 2], -1)
        x = self.y(torch.cat([own, rel], -1)) + self.p(e)
        x = self.enc(torch.cat([self.cls.expand(b, 1, -1), x], 1))[:, 0]
        a = self.out(self.n(x)).view(b, 3, self.rank, 13).float()
        a = torch.cat([a[:, :, :3] * 4, a[:, :, 3:] * 1.5], 2)
        z = torch.einsum("bri,brj,brk->bijk", a[:, 0, 3:], a[:, 1, 3:], a[:, 2, 3:])
        one = a[:, :, :3].sum(2)
        z = z + one[:, 0, :, None, None] + one[:, 1, None, :, None] + one[:, 2, None, None, :]
        # a setting already seen and beaten is not the sharpest
        beat = torch.zeros_like(z); inside = (d.abs() <= G).all(-1) & (d != 0).any(-1)
        bi, ti = inside.nonzero(as_tuple=True); q = k[bi, ti]
        beat[bi, q[:, 0], q[:, 1], q[:, 2]] = 1
        return z - 4 * beat, p[r, i]


def gains(b, rng=None):
    """Random smooth re-colouring of the specimen spectrum, (b, 1, NR*NA) factors."""
    lr = torch.linspace(-1, 1, NR, device=DEV)[None, :, None]; an = torch.arange(NA, device=DEV)[None, None] * math.pi / NA
    r = lambda sd: torch.randn(b, 1, 1, device=DEV) * sd
    g = r(.5) + r(.5) * lr + r(.3) * (lr ** 2 - .33) + r(.25) * torch.cos(2 * an) + r(.25) * torch.sin(2 * an) + r(.2) * torch.cos(4 * lr + r(3))
    return (g * (torch.rand(b, 1, 1, device=DEV) < .8)).exp().flatten(1)


def rollout_loss(net, A, H, vols, b, T, noise):
    v = vols[torch.randint(len(vols), (b,), device=DEV)]; h = H[v]
    o = (torch.rand(b, 3, device=DEV) * (2 * h + 1)[:, None]).long() - h[:, None]           # true position of the start
    flip = 1 - 2 * (torch.rand(b, device=DEV) < .3).long()                                  # blur is symmetric about the optimum
    g = gains(b); lvl = noise[v][:, None]; hist, loss, hit = [], 0, []
    pos = torch.zeros(b, 3, dtype=torch.long, device=DEV)
    c = C.to(DEV).flatten().clamp(min=1)
    for t in range(T):
        d = (o + pos) * flip[:, None] + 7
        P = A[v, d[:, 0], d[:, 1], d[:, 2]]
        P = ((P - lvl).clamp(min=0) * g + lvl) * (1 + torch.randn_like(P) * .2 / c ** .5)
        P = P.clamp(min=1e-3) * (1 + .04 * torch.randn(b, 1, device=DEV))
        y, n, s = features(P); hist.append((y, n, s, pos))
        z, best = net(*[torch.stack(q, 1) for q in zip(*hist)])
        goal = -o - best                                                                     # optimum relative to the sharpest image
        ok = (goal.abs() <= G).all(-1); k = ((goal + G) * torch.tensor([169, 13, 1], device=DEV)).sum(-1)
        ce = F.cross_entropy(z.flatten(1), k.clamp(0, 2196), reduction="none", label_smoothing=.02)
        loss = loss + (ce * ok).mean() / T; hit.append((z.flatten(1).argmax(1) == k).float().mean().detach())
        with torch.no_grad():
            m = torch.multinomial((z.flatten(1) / (1 + torch.rand(b, 1, device=DEV))).softmax(1), 1)[:, 0]
            m = torch.where(torch.rand(b, device=DEV) < .5, z.flatten(1).argmax(1), m)
            q = best + torch.stack([m // 169, m // 13 % 13, m % 13], 1) - G
            q = torch.where(torch.rand(b, 1, device=DEV) < .2, best + torch.randint(-2, 3, (b, 3), device=DEV), q)
            lim = (h + 2)[:, None]
            pos = torch.maximum(torch.minimum(o + q, lim), -lim) - o
    return loss, torch.stack(hit)


@torch.no_grad()
def episodes(net, A, H, v, tau, cap=50, first=None):
    """Every start of volume v under the official rules. Returns images used and final distance (99: left the area)."""
    h = int(H[v]); r = torch.arange(-h, h + 1, device=DEV)
    o = torch.cartesian_prod(r, r, r); b = len(o); pos = torch.zeros_like(o); ids = torch.arange(b, device=DEV)
    steps = torch.zeros(b, dtype=torch.long, device=DEV); dist = torch.full((b,), 98, device=DEV); synth = torch.zeros(b, device=DEV); hist = []
    for t in range(cap):
        d = o[ids] + pos
        left = (d.abs() > h + 2).any(-1); dist[ids[left]] = 99; steps[ids[left]] = t + 1
        ids, pos, d = ids[~left], pos[~left], d[~left]; hist = [tuple(q[~left] for q in e) for e in hist]
        if not len(ids): break
        synth[ids] += (d.abs() > h).any(-1)
        hist.append((*features(A[v, d[:, 0] + 7, d[:, 1] + 7, d[:, 2] + 7]), pos))
        z, best = net(*[torch.stack(q, 1) for q in zip(*hist)])
        p = z.flatten(1).softmax(1); here = p[:, 1098]                                       # the sharpest image is the optimum
        extra = (best != pos).any(-1).long()
        stop = (here > tau) | (t + 1 + extra >= cap)
        steps[ids[stop]] = t + 1 + extra[stop]; dist[ids[stop]] = (o[ids] + best).abs().sum(-1)[stop]
        p[:, 1098] = 0
        m = p.argmax(1); q = best + torch.stack([m // 169, m // 13 % 13, m % 13], 1) - G
        k = ~stop; ids, pos = ids[k], q[k]; hist = [tuple(a[k] for a in e) for e in hist]
        if not len(ids): break
    return steps.cpu().numpy(), dist.cpu().numpy(), (synth / steps.clamp(min=1)).cpu().numpy()


def report(net, A, H, vols, taus=(.3, .5, .7, .85)):
    net.eval(); out = {}
    for tau in taus:
        R = [episodes(net, A, H, int(v), tau) for v in vols]
        n, d, y = (np.concatenate(q) for q in zip(*R))
        out[tau] = dict(exact=float((d == 0).mean()), by_volume=[float((r[1] == 0).mean()) for r in R], steps=float(n.mean()), within1=float((d <= 1).mean()), left=float((d == 99).mean()), synthetic=float(y.mean()), n=len(n))
    net.train(); return out


if __name__ == "__main__":
    fold, steps, seed = map(int, sys.argv[1:4]); tag = sys.argv[4] if len(sys.argv) > 4 else "a"
    torch.manual_seed(seed); torch.backends.cuda.matmul.allow_tf32 = True
    f = [q for q in json.load(open("../../ext/SEM-FASTGym/configs/folds_cv5.json"))["folds"] if q["fold"] == fold][0]
    A, H = load(); va = torch.tensor([VOL.index(v) for v in f["val"]], device=DEV); tr = torch.tensor([i for i in range(40) if VOL[i] not in f["val"]], device=DEV)
    noise = torch.stack([features(A[i][tuple(torch.cartesian_prod(*[torch.arange(5 - int(H[i]), 10 + int(H[i]), device=DEV)] * 3).T)])[1].exp().quantile(.02) * .97 for i in range(40)])
    net = Belief().to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.03)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05); t0 = time.time()
    for it in range(1, steps + 1):
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            loss, hit = rollout_loss(net, A, H, tr, 512, int(torch.randint(6, 13, ())), noise)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if it % (steps // 8) == 0:
            r = report(net, A, H, va, (.5,) if it < steps else (.2, .3, .4, .5, .6, .7, .8, .9))
            print(f"fold {fold} it {it} {time.time()-t0:.0f}s loss {loss:.3f} hit@1,3,5 {[round(float(hit[k]), 2) for k in (0, 2, 4)]}", " ".join(f"tau{k}: {v['exact']:.3f}/{v['steps']:.1f}/w1 {v['within1']:.2f}/left {v['left']:.3f}" for k, v in r.items()), flush=True)
    torch.save(net.state_dict(), f"../../outputs/3.25/belief_{tag}_f{fold}_s{seed}.pt"); json.dump(r, open(f"../../outputs/3.25/belief_{tag}_f{fold}_s{seed}.json", "w"))
