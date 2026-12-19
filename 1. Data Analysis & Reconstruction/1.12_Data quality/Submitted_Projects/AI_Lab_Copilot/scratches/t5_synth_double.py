"""Track T: the supervisor's bounded run (2026-12-16 11:50): double tips synthesised on the fly from clean windows.

    conda run -n microhack --no-capture-output python scratches/t5_synth_double.py smoke   # self-check + 40 steps
    conda run -n microhack --no-capture-output python scratches/t5_synth_double.py run     # 15,000 steps

Synthesis per sample (sign checked against the simulator, scratches/t5_sign_check.py: the simulator's image is
x(p) = max(S(p), S(p - d) - dz)): distance U(5, 40) nm, bearing U(0, 2 pi), offset snapped to the pixel grid,
dz U(0, 3) nm, onset row r0 with at least |dv|/px + 8 rows after it; rows >= r0, both channels:
x = max(x, x[r - dv, c - du] - dz), then row medians removed again. Random x-flip: columns reversed, trace and
retrace swapped, du -> -du. Source: clean windows (class 0, relief > 5 nm) of train (windows/) and train_sparse
(windows_v2/ only; the union over both folders counted train_sparse twice).
Model: t3_doubletip backbone, all of it trained, lr 1e-4, 15,000 steps, batch 32. Outputs: offset (du, dv) as
2.5 nm bins over +-75 (fast) x +-45 (slow) nm, cross-entropy; height difference dz by regression (smooth L1).
The second tip is treated as sharp; its shape is not modelled. There are no windows without a double tip in training.
Evaluation: (a) synthetic double tips on clean tune / tune_sparse windows (1,500, fixed seed); (b) the same 1,500
real unseen visible double-tip windows as t4_position_head (tune, tune_sparse over both folders, seed 1).
Gratings reported separately. Marks (supervisor, fixed before the run): (b) without gratings >= 40 % within 5 nm,
mirrored <= 5 %, unseen loss falling.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from copilot.learned import data, train as T                      # noqa: E402
from copilot.learned.tipnet import TipNetDense                     # noqa: E402
from copilot.official import datasets                              # noqa: E402

BIN, HX, HY = 2.5, 75.0, 45.0
NX, NY = int(2 * HX / BIN) + 1, int(2 * HY / BIN) + 1               # 61 x 37
W, V = data.OUT, data.OUT.parent / "windows_v2"
RUNS = data.DATA / "learned" / "runs"
DEV = "cuda"


class Net(TipNetDense):
    def __init__(self):
        super().__init__()
        self.pos, self.dz = nn.Linear(384, NY * NX), nn.Linear(384, 1)
        for m in (self.dense_in, self.dense):
            m.requires_grad_(False)

    def forward(self, x, px):
        h = super(TipNetDense, self).forward(x, px)["_trunk"].float()
        return self.pos(h), self.dz(h)[:, 0]


def category(path: Path, entry: int) -> str:
    return datasets.label(path.name.rsplit("_", 1)[0], int(entry))["sample_category"]


def read(paths, m, idx):
    x = np.empty((len(idx), 2, 128, 512), np.float16)
    for s in np.unique(m["shard"][idx]):
        k = np.flatnonzero(m["shard"][idx] == s)
        x[k] = data.open_windows(paths[s])[m["row"][idx][k]]
    return torch.from_numpy(x)


def clean_pool(names, folders, most, seed):
    paths = data.shards(names, folders)                             # one folder per list
    m = data.load_meta(paths)
    ok = np.flatnonzero((m["cls"] == 0) & (m["relief"] > 5))
    if len(ok) > most:
        ok = np.sort(np.random.default_rng(seed).choice(ok, most, replace=False))
    cat = np.array([category(paths[s], e) for s, e in zip(m["shard"][ok], m["entry"][ok])])
    n_scans = len({(paths[s].name.rsplit("_", 1)[0], e) for s, e in zip(m["shard"][ok], m["entry"][ok])})
    return read(paths, m, ok), torch.tensor(m["pixel"][ok], dtype=torch.float32), cat, n_scans


def real_unseen():
    """The 1,500 windows of t4_position_head / t4_double_only.load(["tune", "tune_sparse"], [V, W], 1500, 1)."""
    paths = data.shards(["tune", "tune_sparse"], [V, W], union=True)
    m = data.load_meta(paths)
    ok = np.flatnonzero(T.double_tip_visible(m) & (m["relief"] > m["tip"][:, 7] + 5))
    ok = np.sort(np.random.default_rng(1).choice(ok, 1500, replace=False))
    cat = np.array([category(paths[s], e) for s, e in zip(m["shard"][ok], m["entry"][ok])])
    tip = m["tip"][ok]
    return dict(x=read(paths, m, ok), px=torch.tensor(m["pixel"][ok], dtype=torch.float32),
                du=torch.tensor(tip[:, 5], dtype=torch.float32), dv=torch.tensor(tip[:, 6], dtype=torch.float32),
                dz=torch.tensor(tip[:, 7], dtype=torch.float32), cat=cat)


def synthesise(x, px, g, flip=True):
    """x (B, 2, 128, 512) float on the GPU, px (B,) -> (x with a second apex, du, dv, dz in nm). g: torch.Generator."""
    B = len(x)
    u = lambda *s: torch.rand(*s, generator=g, device="cpu")
    dist, ang, dz = 5 + 35 * u(B), 2 * np.pi * u(B), 3 * u(B)
    dup = (dist * torch.cos(ang) / px.cpu()).round().long()
    dvp = (dist * torch.sin(ang) / px.cpu()).round().long()
    out = x.clone()
    for b in range(B):
        du, dv = int(dup[b]), int(dvp[b])
        r0 = int(u(1) * (128 - abs(dv) - 8 + 1))                       # rows r0..127, at least |dv| + 8 after r0
        sh = torch.full_like(x[b], -1e4)                                # sh[:, r, c] = x[:, r - dv, c - du]
        rs, re = max(r0, dv), min(128, 128 + dv)
        cs, ce = max(0, du), min(512, 512 + du)
        if rs < re and cs < ce:
            sh[:, rs:re, cs:ce] = x[b, :, rs - dv:re - dv, cs - du:ce - du]
        out[b, :, r0:] = torch.maximum(x[b, :, r0:], sh[:, r0:] - float(dz[b]))
    out = out - out.median(dim=3, keepdim=True).values
    du, dv = dup.float() * px.cpu(), dvp.float() * px.cpu()
    if flip:
        f = u(B) < 0.5
        out[f] = out[f].flip(-1)[:, [1, 0]]
        du = torch.where(f, -du, du)
    return out, du.to(x.device), dv.to(x.device), dz.to(x.device)


def target(du, dv):
    ix = (du / BIN).round().long() + NX // 2
    iy = (dv / BIN).round().long() + NY // 2
    inside = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return iy.clamp(0, NY - 1) * NX + ix.clamp(0, NX - 1), inside


@torch.no_grad()
def evaluate(net, d):
    net.eval()
    logits, dzs = [], []
    for i in range(0, len(d["x"]), 64):
        x = d["x"][i:i + 64].to(DEV).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, z = net(x, d["px"][i:i + 64].to(DEV))
        logits.append(p.float().cpu()); dzs.append(z.float().cpu())
    net.train()
    p, z = torch.cat(logits), torch.cat(dzs)
    t, inside = target(d["du"].cpu(), d["dv"].cpu())
    a = p.argmax(1)
    pu, pv = (a % NX - NX // 2) * BIN, (a // NX - NY // 2) * BIN
    tu, tv = d["du"].cpu(), d["dv"].cpu()
    hit = torch.hypot(pu - tu, pv - tv) <= 5
    mir = torch.hypot(pu + tu, pv + tv) <= 5
    ce = F.cross_entropy(p, t, reduction="none")
    grat = torch.tensor(["grating" in c for c in d["cat"]])
    res = {}
    for name, sel in (("no gratings", ~grat), ("gratings", grat)):
        if sel.any():
            res[name] = {"n": int(sel.sum()), "within_5nm": float(hit[sel].float().mean()),
                         "mirrored": float(mir[sel].float().mean()), "ce": float(ce[sel & inside].mean()),
                         "dz_mae": float((z - d["dz"].cpu())[sel].abs().mean()), "outside_grid": int((sel & ~inside).sum())}
    return res


def fmt(r):
    return "; ".join(f"{k} n {v['n']}: within 5 nm {v['within_5nm']:.0%}, mirrored {v['mirrored']:.0%}, CE {v['ce']:.2f}, "
                     f"dz MAE {v['dz_mae']:.2f}" for k, v in r.items())


def self_check():
    g = torch.Generator().manual_seed(0)
    # a vertical line at column 200 (value 10 in trace, 7 in retrace); its ghost must sit at column 200 + du, dz lower,
    # in the newest row that has both the onset behind it and its source row inside the window
    x = torch.zeros(1, 2, 128, 512, device=DEV)
    x[0, 0, :, 200], x[0, 1, :, 200] = 10.0, 7.0
    seen = {False: 0, True: 0}
    for _ in range(60):
        y, du, dv, dz = synthesise(x, torch.tensor([1.0]), g)
        assert 5 - 1 <= float(torch.hypot(du, dv)) <= 40 + 1
        flipped = float(y[0, 1, 0, 511 - 200]) == 10.0               # flip: columns reversed, channels swapped
        seen[flipped] += 1
        q, ch = (511 - 200, 1) if flipped else (200, 0)
        r, c = 127 - max(-int(dv), 0), q + int(du)                  # du is already negated after a flip
        if int(du) != 0:
            assert abs(float(y[0, ch, r, c]) - (10 - float(dz))) < 1e-4, (flipped, r, c, float(y[0, ch, r, c]))
            assert float(y[0, ch, r, q - int(du)]) == 0.0              # nothing at the mirrored place
    assert min(seen.values()) > 10, seen
    t, inside = target(torch.tensor([0.0, 75.0, -75.0, 80.0]), torch.tensor([0.0, 45.0, -45.0, 0.0]))
    assert t[0] == (NY // 2) * NX + NX // 2 and t[1] == NY * NX - 1 and t[2] == 0 and inside.tolist() == [1, 1, 1, 0]
    print("synthesis and bins: ok", flush=True)


def main(steps, most_train, most_eval, tag, make=None):
    torch.manual_seed(0)
    t0 = time.time()
    xs, ps, cats, n_scans = clean_pool(["train", "train_sparse"], [W, V], most_train, 0)
    print(f"train pool: {len(xs)} clean windows (relief > 5 nm) from {n_scans} scans, "
          f"{sum('grating' in c for c in cats)} on gratings, {time.time()-t0:.0f}s", flush=True)
    ex, ep, ec, en = clean_pool(["tune", "tune_sparse"], [W, V], most_eval, 1)
    sy, du, dv, dz = synthesise(ex.float(), ep, torch.Generator().manual_seed(1))
    synth = dict(x=sy.half(), px=ep, du=du, dv=dv, dz=dz, cat=ec)
    real = real_unseen()
    if most_eval < 1500:
        real = {k: v[:most_eval] for k, v in real.items()}
    print(f"eval: synthetic {len(ex)} windows from {en} tune scans; real unseen {len(real['x'])}, "
          f"{sum('grating' in c for c in real['cat'])} on gratings; outside the grid "
          f"{int((~target(real['du'], real['dv'])[1]).sum())}; {time.time()-t0:.0f}s", flush=True)
    net = (make or Net)().to(DEV)
    sd = torch.load(ROOT / "copilot/learned/models/t3_doubletip.pt", weights_only=True)
    sd = sd.get("model", sd)
    if hasattr(net, "adapt"):
        sd = net.adapt(sd)
    missing = net.load_state_dict(sd, strict=False).missing_keys
    assert sorted(missing) == ["dz.bias", "dz.weight", "pos.bias", "pos.weight"], missing
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, 1e-4, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    g = torch.Generator().manual_seed(2)
    hist, every = [], max(steps // 5, 1)
    for s in range(steps + 1):
        if s % every == 0:
            ra, rb = evaluate(net, synth), evaluate(net, real)
            hist.append({"step": s, "s": round(time.time() - t0), "synthetic": ra, "real": rb})
            print(f"step {s} {time.time()-t0:.0f}s\n  (a) synthetic: {fmt(ra)}\n  (b) real:      {fmt(rb)}", flush=True)
            if s:
                torch.save({"model": net.state_dict(), "step": s}, RUNS / f"t5_synth{tag}.pt")
        if s == steps:
            break
        i = torch.randint(len(xs), (32,))
        x, u, v, z = synthesise(xs[i].to(DEV, non_blocking=True).float(), ps[i], g)
        t, _ = target(u, v)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, zh = net(x, ps[i].to(DEV))
        loss = F.cross_entropy(p.float(), t) + 0.5 * F.smooth_l1_loss(zh.float(), z)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sch.step()
    b0, b1 = hist[0]["real"]["no gratings"], hist[-1]["real"]["no gratings"]
    ces = [h["real"]["no gratings"]["ce"] for h in hist]
    marks = {"real_within_5nm_ge_40": b1["within_5nm"] >= .40, "real_mirrored_le_5": b1["mirrored"] <= .05,
             "real_loss_falling": ces[-1] < ces[0] and ces[-1] <= min(ces[1:]) + 0.05,
             "synthetic_within_5nm": hist[-1]["synthetic"]["no gratings"]["within_5nm"]}
    print("marks:", marks, flush=True)
    out = ROOT / "results/track_t" / f"t5_synth_double{tag}.json"
    out.write_text(json.dumps({"history": hist, "marks": marks, "real_ce_by_eval": ces}, indent=1))
    print("finished", flush=True)


if __name__ == "__main__":
    self_check()
    if "smoke" in sys.argv:
        main(40, 600, 128, "_smoke")
        print("all checks passed")
    elif "run" in sys.argv:
        main(15000, 32000, 1500, "")
