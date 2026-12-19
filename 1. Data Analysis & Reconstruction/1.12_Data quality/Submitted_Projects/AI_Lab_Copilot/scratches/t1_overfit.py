"""Diagnostic: can TipNet overfit 64 fixed windows? Prints class loss and input stats."""
import numpy as np, torch, torch.nn.functional as F
from copilot.learned import data, train as T
from copilot.learned.tipnet import TipNet, render, packed_to_render, kernel_l1, lobe_loss
paths = data.shards(["train"])[:4]
ds = T.Windows(paths)
rng = np.random.default_rng(0)
idx = rng.choice(len(ds), 64, replace=False)
batch = [ds[int(i)] for i in idx]
x, tip, relief, pixel, cls, radius = (torch.stack([b[k] for b in batch]).cuda() for k in range(6))
print("x std per window (nm): min %.2f median %.2f max %.2f" % tuple(np.percentile(x.flatten(1).std(1).cpu().numpy(), [0, 50, 100])))
print("abs max", x.abs().max().item(), "classes", np.bincount(cls.cpu().numpy(), minlength=5))
for use_q in ("full",):
    torch.manual_seed(0)
    net = TipNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4)
    for s in range(301):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, pixel)
        loss, parts = T.losses(out, tip, relief, pixel, cls, radius, 0.2)   # exactly the training loss
        c, k, lo = (torch.tensor(parts[n]) for n in ("cls", "kernel", "lobes"))
        opt.zero_grad(); loss.backward()
        g = sum(p.grad.norm() ** 2 for p in net.stem.parameters()).sqrt().item()
        opt.step()
        if s % 50 == 0:
            print(f"step {s}: class CE {c.item():.3f} acc {(out['cls'].argmax(1) == cls).float().mean().item():.2f} kernel {k.item():.3f} lobes {lo.item():.2f} stem grad {g:.2e} cls logits std over batch {out['cls'].std(0).mean().item():.3e}")

# where does the kernel error come from? (after the 300 steps above)
with torch.no_grad():
    true = render(*packed_to_render(tip), pixel)
    km, kl = packed_to_render(tip)
    k_pred = kernel_l1(render(out["main"].float(), out["lobes"].float(), pixel), true, relief)
    k_main_only = kernel_l1(render(km, kl * torch.tensor([0.] + [1.] * 8, device="cuda"), pixel), true, relief)
    k_nom = kernel_l1(render(torch.tensor([[2.0, 15.0, 0.0]], device="cuda").repeat(64, 1), kl[:, :0], pixel), true, relief)
    for name, v in (("pred", k_pred), ("true apex, no lobes", k_main_only), ("nominal", k_nom)):
        print(f"{name:22s} mean {v.mean():.2f} median {v.median():.2f} max {v.max():.2f}")
    print("pred radius vs true (first 12):", [(round(a, 1), round(b, 1)) for a, b in zip(out['main'][:12, 0].tolist(), radius[:12].tolist())])
    print("pred plateau (first 12):", [round(a, 1) for a in out['main'][:12, 2].tolist()], "half-angle", out['main'][:4, 1].tolist())
    worst = k_pred.argsort(descending=True)[:5]
    for w in worst.tolist():
        print("worst", w, "cls", cls[w].item(), "px", pixel[w].item(), "relief %.1f" % relief[w].item(), "R %.1f" % radius[w].item(), "err %.1f" % k_pred[w].item(), "nominal err %.1f" % k_nom[w].item())
