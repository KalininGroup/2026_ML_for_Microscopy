"""Can the dense tip model memorise 64 fixed windows? Compares with the lobe model on the same batch (track T)."""
import numpy as np, torch
from copilot.learned import data, train as T
from copilot.learned.tipnet import build_model, packed_to_render, predicted_kernel, render, union_l1
paths = data.shards(["train"])[:4]
ds = T.Windows(paths)
idx = np.random.default_rng(0).choice(len(ds), 64, replace=False)
batch = [ds[int(i)] for i in idx]
x, tip, relief, pixel, cls, radius = (torch.stack([b[k] for b in batch]).cuda() for k in range(6))
true = render(*packed_to_render(tip), pixel)
for name in ("lobes", "dense"):
    torch.manual_seed(0)
    net = build_model(name).cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4)
    for s in range(601):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, pixel)
        loss, parts = T.losses(out, tip, relief, pixel, cls, radius, 0.2)
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 150 == 0:
            with torch.no_grad():
                u = union_l1(predicted_kernel(out, pixel).float(), true, relief).mean().item()
            print(f"{name} step {s}: bounded kernel error {u:.2f} nm, class acc "
                  f"{(out['cls'].argmax(1) == cls).float().mean().item():.2f}", flush=True)
