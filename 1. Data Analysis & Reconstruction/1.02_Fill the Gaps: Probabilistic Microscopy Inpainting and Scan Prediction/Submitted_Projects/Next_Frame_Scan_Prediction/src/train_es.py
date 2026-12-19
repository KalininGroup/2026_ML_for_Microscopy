"""Stochastic SICM network for plausible samples: the U-Net of sicm_v2 with two extra noise inputs (white noise at full
and at 1/8 resolution), fine-tuned with an energy score on 8x8 patches of the holes. The energy score is a proper scoring
rule: it is lowest when the samples follow the true conditional distribution, so each call draws one plausible fill.
usage: train_es.py name minutes seed     (bank data/bank_sicm_*.npy = training scenes; checkpoint = best energy score on S2)"""
from model import *; import time
BS, CR, P, NZ, LR = 8, 176, 8, 2, 3e-4

def with_noise(I, gen=None):
    B, _, H, W = I.shape; r = lambda *s: torch.randn(*s, generator=gen).to(I.device) if gen is not None else torch.randn(*s, device=I.device)
    c = F.interpolate(r(B, 1, -(-H//8), -(-W//8)), size=(H, W), mode="bilinear", align_corners=False)
    return torch.cat([I, r(B, 1, H, W), c/c.std().clamp(min=1e-6)], 1)

def energy_score(g, x1, x2, m):
    """Patch energy score on missing pixels, each image scaled by its value range (scale-free, like log-MSE)."""
    dr = g.amax((1, 2, 3), keepdim=True)-g.amin((1, 2, 3), keepdim=True)+1e-3
    u = lambda a: F.unfold(a/dr, P, stride=P); M = F.unfold(m.float(), P, stride=P); G = u(g)
    n = lambda a: torch.sqrt((a**2*M).sum(1)+1e-8); w = (M.sum(1) > 0).float()
    return ((.5*(n(u(x1)-G)+n(u(x2)-G))-.5*n(u(x1)-u(x2)))*w).sum()/w.sum().clamp(min=1)

@torch.no_grad()
def draw(net, x, m, pre=None, n=1, gen=None):
    """n samples (n,H,W) for one image; measured pixels copied back exactly."""
    b, l, mu, sd = (pre or prepare(x, m))[:4]; H, W = x.shape; ph, pw = (-H) % 16, (-W) % 16
    t = lambda a: F.pad(torch.from_numpy(np.asarray(a, np.float32))[None, None], (0, pw, 0, ph), mode="replicate")
    I = make_input(t(b), t(l), t(m), 0.).repeat(n, 1, 1, 1).to(DEV); net.eval(); o, _ = net(with_noise(I, gen))
    return np.where(m[None], o[:, 0, :H, :W].float().cpu().numpy()*sd+mu, x[None])

def load_es(name):
    c = torch.load(ROOT/f"models/{name}.pt", map_location=DEV, weights_only=True); n = UNet(**c["cfg"]).to(DEV); n.load_state_dict(c["sd"]); return n.eval()

if __name__ == "__main__":
    name, mins, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    A = [np.load(ROOT/f"data/bank_sicm_{n}.npy", mmap_mode="r") for n in "gblm"]
    def batch():
        ix = np.sort(rng.choice(len(A[0]), BS, replace=False)); i, j = rng.integers(0, 25), rng.integers(0, 81)
        out = [torch.from_numpy(np.asarray(a[ix, i:i+CR, j:j+CR], np.float32))[:, None].to(DEV) for a in A]
        if rng.random() < .5: out = [o.flip(2) for o in out]
        if rng.random() < .5: out = [o.flip(3) for o in out]
        if rng.random() < .3: out = [o.transpose(2, 3) for o in out]
        s = float(np.exp(rng.normal(0, .15))); d = float(rng.normal(0, .2)); return [o*s+d for o in out[:3]]+[out[3]]
    src = torch.load(ROOT/"models/sicm_v2.pt", map_location=DEV, weights_only=True); cfg = {"b": src["cfg"]["b"], "inc": 4+NZ}
    net = UNet(**cfg).to(DEV); sd = net.state_dict()
    for k, v in src["sd"].items():
        if k == "d.0.0.weight": w = torch.randn_like(sd[k])*.02; w[:, :4] = v; sd[k] = w      # new noise inputs start small
        else: sd[k] = v
    net.load_state_dict(sd)
    VAL = []
    for k in eval_subset("val", 5).key:
        g = images()[k].astype(float)
        for p, f in BENCH[::2]:
            m = bench_mask(k, g.shape, p, f, seed=77); x = np.where(m, 0, g); VAL.append((g, m, x, prepare(x, m)))
    def validate(model):
        gen = torch.Generator().manual_seed(1234); R = []
        for g, m, x, pre in VAL:
            S = draw(model, x, m, pre, 2, gen); T = lambda a: torch.from_numpy(a[None, None]).float()
            e = energy_score(T(g), T(S[0]), T(S[1]), T(m)).item(); c = compute_metrics(g, S[0], m); R.append((e, c["PSNR"], c["spectrum_error"], c["distribution_distance"]))
        return dict(zip(("es", "PSNR", "spectrum_error", "distribution_distance"), np.mean(R, 0).round(5).tolist()))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    evalnet = UNet(**cfg).to(DEV); t0 = time.time(); best = 1e9; it = 0; L = []; lastv = 0
    print(name, "start", flush=True)
    while True:
        fr = (time.time()-t0)/60/mins
        if fr >= 1: break
        for q in opt.param_groups: q["lr"] = LR*min(1, (it+1)/200)*(.5*(1+np.cos(np.pi*fr))+.01)
        g, b, l, m = batch(); I = make_input(b, l, m, 0.); net.train()
        x1, _ = net(with_noise(I)); x2, _ = net(with_noise(I)); loss = energy_score(g, x1, x2, m)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); it += 1
        with torch.no_grad():
            dcy = min(.999, it/(it+50))
            for kk, vv in net.state_dict().items(): ema[kk].lerp_(vv, 1-dcy) if vv.is_floating_point() else ema[kk].copy_(vv)
        if it % 50 == 0: L.append(loss.item())
        if time.time()-lastv > 150 or (time.time()-t0)/60 >= mins:
            evalnet.load_state_dict(ema); v = validate(evalnet); lastv = time.time()
            print(f"it {it} {(time.time()-t0)/60:.1f}min loss {np.mean(L[-10:]) if L else float('nan'):.4f} | val {v}", flush=True)
            if v["es"] < best: best = v["es"]; torch.save({"cfg": cfg, "sd": ema, "it": it, "args": sys.argv[1:], "val": v}, ROOT/f"models/{name}.pt")
    print("best val energy score", best, "iterations", it)
