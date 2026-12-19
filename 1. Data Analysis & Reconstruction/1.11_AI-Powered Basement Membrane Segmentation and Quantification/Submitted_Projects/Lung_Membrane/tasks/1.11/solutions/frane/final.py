"""Final models: train on ALL 9 TEM masks, predict every TEM image (46) and the 7 SBF-SEM slices. No score on TEM comes from here
(the 9 masks are training data now); honest TEM scores are the cross-validated ones. SBF-SEM slice 0031 has an expert mask that
was never trained on, so it is an external test on a different microscope.
Takes train.py arguments (--model --steps --cldice --seed --name ...). Writes cache/final_<name>/<image>.npz"""
import logging, os, time; logging.disable(50)
from train import *
from final_io import stack
if __name__ == "__main__":
    t0 = time.time(); net = build(); ps = [p for p in net.parameters() if p.requires_grad]; opt = torch.optim.AdamW(ps, a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.1); sc = torch.amp.GradScaler("cuda", enabled=CUDA); net.train()
    for s in range(a.steps):
        g, t, w = zip(*[sample(IDS) for _ in range(a.bs)]); x = torch.from_numpy((np.stack(g)[:, None] - MU) / SD).to(dev); t, w = (torch.from_numpy(np.stack(v)[:, None]).to(dev) for v in (t, w))
        with amp(): o = net(x)
        l = loss_fn(o.float(), t, w); opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(ps, 1.0); sc.step(opt); sc.update(); sch.step()
        if s % 100 == 0: print(f"{a.name} step{s} loss {l.item():.3f} {time.time()-t0:.0f}s", flush=True)
    O = B / f"cache/final_{a.name}"; O.mkdir(parents=True, exist_ok=True); lim = int(os.environ.get("LIMIT", 0)); L = stack(); L = L[:lim] + L[-1:] if lim else L
    for k, im, px in L: np.savez_compressed(O / f"{k}.npz", p=predict(net, norm(to_work(im, px))).astype(np.float16), px=px); print(k, round(px, 2), f"{time.time()-t0:.0f}s", flush=True)
