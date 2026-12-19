"""Track T: can double tips be learned from double-tip windows alone? (a) memorise 400, (b) all visible ones, scored on unseen scans."""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.learned import data, train as T
from copilot.learned.tipnet import TipParams, build_model, pack_tip, packed_to_render, render, union_l1

def load(names, folders, most=None, seed=0):
    paths = data.shards(names, folders, union=True)
    m = data.load_meta(paths)
    ok = np.flatnonzero(T.double_tip_visible(m) & (m["relief"] > m["tip"][:, 7] + 5))
    if most and len(ok) > most:
        ok = np.sort(np.random.default_rng(seed).choice(ok, most, replace=False))
    x = np.empty((len(ok), 2, 128, 512), np.float16)
    for s in np.unique(m["shard"][ok]):
        k = np.flatnonzero(m["shard"][ok] == s)
        x[k] = data.open_windows(paths[s])[m["row"][ok][k]]
    t = lambda k: torch.tensor(m[k][ok], dtype=torch.float32).cuda()
    return dict(x=torch.from_numpy(x).cuda(), tip=t("tip"), relief=t("relief"), pixel=t("pixel"), radius=t("radius"), cls=torch.tensor(m["cls"][ok]).long().cuda())

NOM = torch.tensor(pack_tip(TipParams()), dtype=torch.float32).cuda()

@torch.no_grad()
def test(net, d):
    net.eval(); r = []
    for i in range(0, len(d["x"]), 64):
        s = slice(i, i + 64); tip, px, rel = d["tip"][s], d["pixel"][s], d["relief"][s]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            k = net(d["x"][s].float(), px)["kernel"]
        k = k.float(); true = render(*packed_to_render(tip), px); nom = render(*packed_to_render(NOM.expand(len(tip), -1)), px)
        dx, dy = (tip[:, 5] / px).round().long(), (tip[:, 6] / px).round().long()
        j = torch.arange(len(tip)).cuda()
        at = lambda K, q: torch.maximum(K[j, (40 + q * dy).clamp(0, 80), (72 + q * dx).clamp(0, 144)], -rel)
        span = at(true, 1) - at(nom, 1)
        r.append(torch.stack([union_l1(k, true, rel), union_l1(nom, true, rel), (at(k, 1) - at(nom, 1)) / span, (at(k, -1) - at(nom, -1)) / span, span], 1))
    net.train(); r = torch.cat(r).cpu().numpy(); g = r[:, 4] > 3
    return f"error {r[:,0].mean():.2f} nm (nominal {r[:,1].mean():.2f}); second apex drawn median {np.median(r[g,2]):.2f}, mirrored {np.median(r[g,3]):.2f}; drawn > 0.5 and mirrored < 0.25 in {np.mean((r[g,2]>.5)&(r[g,3]<.25)):.0%}"

def run(label, tr, te, steps, lr, init=None):
    torch.manual_seed(0); net = build_model("dense").cuda()
    if init: net.load_state_dict(torch.load(init, weights_only=True)["model"])
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)
    t0 = time.time()
    for s in range(steps + 1):
        if s % (steps // 5) == 0:
            print(f"{label} step {s} {time.time()-t0:.0f}s | train: {test(net, {k: v[:400] for k, v in tr.items()})}" + (f" | unseen: {test(net, te)}" if te else ""), flush=True)
        if s == steps: break
        i = torch.randint(len(tr["x"]), (32,)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(tr["x"][i].float(), tr["pixel"][i])
        loss, _ = T.losses(out, tr["tip"][i], tr["relief"][i], tr["pixel"][i], tr["cls"][i], tr["radius"][i], .2)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()

if __name__ == "__main__":
    W = data.OUT; V = W.parent / "windows_v2"
    few = load(["train"], [W], 400)
    run("memorise 400, from scratch", few, None, 2500, 3e-4)
    tr, te = load(["train", "train_sparse"], [W, V], 14000), load(["tune", "tune_sparse"], [V, W], 1500, 1)
    print("double only: train", len(tr["x"]), "unseen", len(te["x"]), flush=True)
    m = Path(__file__).resolve().parents[1] / "copilot/learned/models/t3_doubletip.pt"
    run("double only, from t3", tr, te, 10000, 2e-4, m)
    run("double only, from scratch", tr, te, 10000, 3e-4)
