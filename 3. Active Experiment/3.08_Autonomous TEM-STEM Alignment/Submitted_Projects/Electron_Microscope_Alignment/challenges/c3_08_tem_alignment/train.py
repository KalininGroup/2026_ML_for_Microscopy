"""Train on endless simulated Ronchigrams of random carbon films with shot noise. TEM-view is never used here."""
import argparse, json, math, time
import torch
from model import Net
from ronch_sim import RANGE, UNIT, Ronchigram, standardise

a = argparse.ArgumentParser()
a.add_argument("--out", required=True); a.add_argument("--minutes", type=float, default=40)
a.add_argument("--offsets", default="-100,0,100"); a.add_argument("--smin", type=float, default=.003); a.add_argument("--smax", type=float, default=1.1)
a.add_argument("--bs", type=int, default=64); a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--init"); a.add_argument("--coarse", action="store_true", help="full-range errors only, plain L1 in units of the hidden range")
a.add_argument("--carbon", action="store_true", help="films with atomic detail, weak or strong, up to 12 nm thick (ronch_sim.carbon)")
a = a.parse_args()
torch.manual_seed(0); torch.backends.cudnn.benchmark = True
dev = "cuda"; sim = Ronchigram(); off = torch.tensor([float(v) for v in a.offsets.split(",")], device=dev); k = len(off)
rng, unit = RANGE.to(dev), UNIT.to(dev)


def batch(b, s=None):
    if s is not None: s = torch.full((b, 1), s, device=dev)
    elif a.coarse: s = torch.empty(b, 1, device=dev).uniform_(.5, 1.05)
    else: s = torch.exp(torch.empty(b, 1, device=dev).uniform_(math.log(a.smin), math.log(a.smax)))
    each = torch.exp(torch.empty(b, 10, device=dev).uniform_(math.log(.1), 0))     # terms need not shrink together
    p = (torch.rand(b, 10, device=dev) * 2 - 1) * rng * s * torch.where(torch.rand(b, 1, device=dev) < (0. if a.coarse else .5), each, 1.)
    q = p[:, None].repeat(1, k, 1); q[..., 0] += off
    if a.carbon: f, d = sim.carbon(b); x = sim.through(q.view(-1, 10), f.repeat_interleave(k, 0), d.repeat_interleave(k)).view(b, k, 256, 256)
    else: x = sim(q.view(-1, 10), sim.film(b).repeat_interleave(k, 0)).view(b, k, 256, 256)
    dose = torch.exp(torch.empty(b, 1, 1, 1, device=dev).uniform_(*((math.log(100), math.log(30000)) if a.carbon else (math.log(30), math.log(3000)))))
    noisy = torch.poisson(x * dose) / dose
    x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < .8, noisy, x)
    return standardise(x, sim.mask), p * unit


net = Net(k).to(dev).to(memory_format=torch.channels_last); ema = None
if a.init: net.load_state_dict(torch.load(a.init, weights_only=True)["net"])
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
avg = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.999), use_buffers=True)


def lossf(x, y, n=net):
    with torch.autocast("cuda", dtype=torch.bfloat16): m, b = n(x)
    if a.coarse:
        m = torch.asinh(m) * rng * unit                       # the network's raw output, in units of the range
        return ((m - y).abs() / (rng * unit)).mean(), m
    return ((m - y).abs() * torch.exp(-b) + b).mean(), m


t0 = time.time(); step = 0; run = 0.
while (f := (time.time() - t0) / 60 / a.minutes) < 1:
    for g in opt.param_groups: g["lr"] = a.lr * min(1, (step + 1) / 500) * (.5 + .5 * math.cos(math.pi * f))
    x, y = batch(a.bs); l, _ = lossf(x, y); opt.zero_grad(); l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); avg.update_parameters(net); step += 1
    run = .99 * run + .01 * l.item() if step > 1 else l.item()
    if step % 2000 == 0:
        avg.eval(); r = {}
        with torch.no_grad():
            for s in ((1.,) if a.coarse else (1., .3, .1, .03, .01, .003)):
                e = [(lossf(*(z := batch(a.bs, s)), n=avg)[1] - z[1]).abs() for _ in range(6)]; y0 = z[1].abs().mean()
                if a.coarse: r["per term"] = torch.cat(e).mean(0).cpu().numpy().round(1).tolist()
                r[s] = f"{torch.cat(e).mean().item():.3f}/{y0.item():.3f}"
        print(json.dumps({"min": round((time.time() - t0) / 60, 1), "step": step, "loss": round(run, 3), "err/size": r}), flush=True)
        torch.save({"net": avg.module.state_dict(), "offsets": off.tolist()}, a.out)
torch.save({"net": avg.module.state_dict(), "offsets": off.tolist()}, a.out); print("done", step)
