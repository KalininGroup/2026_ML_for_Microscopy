"""Track T, T1: train the tip network on the windows of `copilot.learned.data`. Resumable, with a time budget.

    conda run -n microhack --no-capture-output python -m copilot.learned.train run1 --hours 8
    conda run -n microhack python -m copilot.learned.train                     # self-check (tiny run)

Run folder: <data>/learned/runs/<name>/ with `last.pt` (model, optimiser, step; written at every evaluation),
`best.pt` (lowest evaluation kernel error: `kernel_nm` for the lobe model, the bounded `union_nm` for the dense
model), `log.jsonl` (one record per evaluation) and `config.json`. Starting
a run whose folder has `last.pt` resumes it. Shards that the data builder finishes while training runs are
picked up at the next evaluation, so training can start before generation ends. `--data a,b` reads windows from
several folders; for each list the last folder that has it wins (config.json records which folder each list used).

Loss per window: kernel error (`tipnet.kernel_l1`: mean |pred - true| in nm over the kernel, both clipped at the
reachable depth `relief`; smooth maximum over the lobe slots with tau falling from 1 to 0.05 nm in the first 30 %
of the steps) + 0.5 |log effective radius error| + 0.2 cross-entropy of the class of the newest line + 0.1 L1 of
`log_err` against the log of its own kernel error (confidence) + 0.2 `tipnet.lobe_loss` (pulls the nearest slot to each
true lobe and trains slot presence; the kernel loss alone cannot revive a slot below the reachable depth).

Evaluation on a fixed subset of the tune lists (every EVAL_EVERY-th window): kernel error with the exact maximum
against the nominal tip as the do-nothing baseline (all windows, and windows after a tip change), effective-radius
error, class accuracy and macro-F1. Numbers here are training diagnostics, not results: the T2 accuracy number
is computed separately.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from copilot.contracts import NOMINAL_TIP
from copilot.learned import data
from copilot.learned.tipnet import (build_model, effective_radius, kernel_l1, lobe_loss, pack_tip, packed_to_render,
                                    predicted_kernel, render, union_l1)

RUNS = data.DATA / "learned" / "runs"
TRAIN_LISTS = ("train", "train_sparse")
EVAL_LISTS = ("tune", "tune_sparse")
EVAL_EVERY = 3


class Windows(Dataset):
    """Windows of finished shards. Shard arrays are memory-mapped lazily (also inside loader workers)."""

    def __init__(self, paths, take=None):
        self.paths = list(paths)
        self.meta = data.load_meta(self.paths)
        self.index = np.arange(len(self.meta["line"])) if take is None else np.asarray(take)
        self._maps = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j = int(self.index[i])
        s, r = int(self.meta["shard"][j]), int(self.meta["row"][j])
        if s not in self._maps:
            self._maps[s] = data.open_windows(self.paths[s])
        m = self.meta
        return (torch.from_numpy(np.asarray(self._maps[s][r], np.float32)),
                torch.tensor(m["tip"][j], dtype=torch.float32), torch.tensor(m["relief"][j], dtype=torch.float32),
                torch.tensor(m["pixel"][j], dtype=torch.float32), torch.tensor(m["cls"][j], dtype=torch.long),
                torch.tensor(m["radius"][j], dtype=torch.float32))

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_maps"] = {}
        return state


DOUBLE = 3                  # Auburn class index of the double tip


def double_tip_visible(meta: dict) -> np.ndarray:
    """Proxy: can the second apex of a double-tip window be seen in its newest stripe? It must reach the surface
    (reachable relief above its recess + 0.3 nm) and enough lines must have passed since the onset to cover its
    slow-axis offset |dv| (a lobe pointing at rows not yet scanned shows only |dv| lines later; critique)."""
    lobe = meta["tip"][:, 4:12]                       # first packed lobe: present, du, dv, recess, ...
    since = (meta["line"] - meta["onset"]) * meta["pixel"]
    return ((meta["cls"] == DOUBLE) & (lobe[:, 0] > 0.5) & (meta["relief"] > lobe[:, 3] + 0.3)
            & (since >= np.abs(lobe[:, 2])))


def mix_weights(meta: dict, double_share: float | None):
    """Per-window sampling weights so that double tips make up `double_share` of the windows with a changed tip,
    by raising the weight of the double-tip windows whose second apex is visible (proxy above); all other windows
    keep weight 1, nothing is dropped. Returns (weights or None, mix summary)."""
    changed = meta["cls"] > 0
    dbl = meta["cls"] == DOUBLE
    vis = double_tip_visible(meta)
    n_other, n_vis, n_hid = int((changed & ~dbl).sum()), int(vis.sum()), int((dbl & ~vis).sum())
    before = float((n_vis + n_hid) / max(changed.sum(), 1))
    summary = {"windows": int(len(changed)), "changed": int(changed.sum()), "double": n_vis + n_hid,
               "double_visible": n_vis, "double_share_before": round(before, 4)}
    if not double_share:
        return None, summary
    a = max(1.0, (double_share * n_other / (1 - double_share) - n_hid) / max(n_vis, 1))
    w = np.ones(len(changed))
    w[vis] = a
    after = (a * n_vis + n_hid) / (a * n_vis + n_hid + n_other)
    summary.update(weight_visible_double=round(a, 3), double_share_after=round(after, 4),
                   visible_double_share_after=round(a * n_vis / (a * n_vis + n_hid + n_other), 4))
    return w, summary


def load_init(path, dev, tries: int = 20, wait_s: float = 30.0):
    """Model weights of another run's checkpoint as a start point. Retries: a checkpoint another run is writing
    (torch.save is not atomic) can fail to load for a moment."""
    for k in range(tries):
        try:
            return torch.load(path, map_location=dev, weights_only=False)["model"]
        except Exception as e:                          # noqa: BLE001 - any read failure: wait and retry
            if k == tries - 1:
                raise
            print(f"init checkpoint not readable yet ({type(e).__name__}); retry in {wait_s:.0f} s", flush=True)
            time.sleep(wait_s)


def losses(out, tip, relief, pixel, cls, radius, tau):
    true = render(*packed_to_render(tip), pixel)
    if "kernel" in out:                 # dense model: bounded error of the drawn kernel, no lobe parameters
        k = union_l1(out["kernel"], true, relief)
        r = (torch.log(effective_radius(out["main"])) - torch.log(radius)).abs()
        c = F.cross_entropy(out["cls"], cls, reduction="none")
        e = (out["log_err"] - torch.log(k.detach() + 0.05)).abs()
        total = k + 0.5 * r + 0.2 * c + 0.1 * e
        return total.mean(), {"kernel": k.mean().item(), "radius": r.mean().item(), "cls": c.mean().item(),
                              "conf": e.mean().item()}
    pred = render(out["main"], out["lobes"], pixel, tau=tau)
    k = kernel_l1(pred, true, relief)
    r = (torch.log(effective_radius(out["main"])) - torch.log(radius)).abs()
    c = F.cross_entropy(out["cls"], cls, reduction="none")
    e = (out["log_err"] - torch.log(k.detach() + 0.05)).abs()
    lo = lobe_loss(out, tip, relief)
    total = k + 0.5 * r + 0.2 * c + 0.1 * e + 0.2 * lo
    return total.mean(), {"kernel": k.mean().item(), "radius": r.mean().item(), "cls": c.mean().item(),
                          "conf": e.mean().item(), "lobes": lo.mean().item()}


@torch.no_grad()
def evaluate(net, loader, dev) -> dict:
    net.eval()
    ks, k0s, us, u0s, rad, cls_p, cls_t, post = [], [], [], [], [], [], [], []
    nominal = None
    for x, tip, relief, pixel, cls, radius in loader:
        x, tip, relief, pixel = x.to(dev), tip.to(dev), relief.to(dev), pixel.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = net(x, pixel)
        true = render(*packed_to_render(tip), pixel)
        if nominal is None or len(nominal) != len(x):
            nominal = torch.tensor(pack_tip(NOMINAL_TIP), dtype=torch.float32, device=dev).repeat(len(x), 1)
        pred, nom = predicted_kernel(out, pixel).float(), render(*packed_to_render(nominal), pixel)
        ks.append(kernel_l1(pred, true, relief).cpu())
        k0s.append(kernel_l1(nom, true, relief).cpu())
        us.append(union_l1(pred, true, relief).cpu())
        u0s.append(union_l1(nom, true, relief).cpu())
        rad.append((effective_radius(out["main"]).cpu() - radius).abs())
        cls_p.append(out["cls"].argmax(1).cpu())
        cls_t.append(cls)
        post.append(cls > 0)
    net.train()
    k, k0, rad, u, u0 = torch.cat(ks), torch.cat(k0s), torch.cat(rad), torch.cat(us), torch.cat(u0s)
    p, t, post = torch.cat(cls_p), torch.cat(cls_t), torch.cat(post)
    f1 = []
    for c in range(5):
        tp = ((p == c) & (t == c)).sum().item()
        denom = (p == c).sum().item() + (t == c).sum().item()
        f1.append(2 * tp / denom if denom else float("nan"))
    return {"n": len(k), "kernel_nm": k.mean().item(), "kernel_nominal_nm": k0.mean().item(),
            "union_nm": u.mean().item(), "union_nominal_nm": u0.mean().item(),
            "union_post_nm": u[post].mean().item() if post.any() else None,
            "kernel_post_nm": k[post].mean().item() if post.any() else None,
            "kernel_post_nominal_nm": k0[post].mean().item() if post.any() else None,
            "radius_mae_nm": rad.mean().item(), "radius_post_mae_nm": rad[post].mean().item() if post.any() else None,
            "class_acc": (p == t).float().mean().item(), "class_macro_f1": float(np.nanmean(f1))}


def train(name: str, *, hours: float = 8.0, steps: int = 200_000, batch: int = 32, lr: float = 3e-4,
          eval_interval: int = 2000, workers: int = 6, folder=None, runs: Path | None = None,
          seed: int = 0, quiet: bool = False, model: str = "lobes", union_train: bool = False,
          double_share: float | None = None, init=None) -> dict:
    """Train or resume run `name`; return the last evaluation record."""
    run = Path(runs or RUNS) / name
    run.mkdir(parents=True, exist_ok=True)
    cfg = {"steps": steps, "batch": batch, "lr": lr, "eval_interval": eval_interval, "seed": seed, "model": model,
           "union_train": union_train, "double_share": double_share, "init": str(init) if init else None,
           "train_lists": TRAIN_LISTS, "eval_lists": EVAL_LISTS, "data": str(folder or data.OUT)}
    cfg["shards"] = {n: sorted({str(p.parent) for p in data.shards([n], folder, union=union_train and n in TRAIN_LISTS)})
                     for n in (*TRAIN_LISTS, *EVAL_LISTS)}
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = build_model(model).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    warm = min(1000, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    step, best = 0, math.inf
    key = "union_nm" if model == "dense" else "kernel_nm"           # what "best" means
    if (run / "last.pt").is_file():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        if not quiet:
            print(f"resumed {name} at step {step}", flush=True)
    elif init:
        net.load_state_dict(load_init(init, dev))
        if not quiet:
            print(f"{name}: model weights from {init}", flush=True)
    eval_paths = data.shards(EVAL_LISTS, folder)
    if not eval_paths:
        raise FileNotFoundError("no tune shards; build them first: python -m copilot.learned.data tune")
    eval_set = Windows(eval_paths)
    eval_set = Windows(eval_paths, take=np.arange(0, len(eval_set), EVAL_EVERY))
    eval_loader = DataLoader(eval_set, batch_size=64, num_workers=min(workers, 2))
    deadline = time.time() + hours * 3600
    record = {}
    gen = torch.Generator().manual_seed(seed + step)
    while step < steps and time.time() < deadline:
        train_paths = data.shards(TRAIN_LISTS, folder, union=union_train)   # also picks up newly finished shards
        if not train_paths:
            raise FileNotFoundError("no train shards; build them first: python -m copilot.learned.data train")
        train_set = Windows(train_paths)
        n = min(eval_interval, steps - step)
        weights, mix = mix_weights(train_set.meta, double_share)
        if "mix" not in cfg:
            cfg["mix"] = mix
            (run / "config.json").write_text(json.dumps(cfg, indent=1))
        sampler = (RandomSampler(train_set, replacement=True, num_samples=n * batch, generator=gen) if weights is None
                   else WeightedRandomSampler(weights, num_samples=n * batch, replacement=True, generator=gen))
        loader = DataLoader(train_set, batch_size=batch, num_workers=workers, drop_last=True, sampler=sampler,
                            pin_memory=dev.type == "cuda", persistent_workers=False)
        t0, sums, count = time.time(), {}, 0
        for x, tip, relief, pixel, cls, radius in loader:
            x, tip, relief, pixel, cls, radius = (a.to(dev, non_blocking=True)
                                                  for a in (x, tip, relief, pixel, cls, radius))
            tau = max(0.05, 1.0 - 0.95 * step / (0.3 * steps))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(x, pixel)
            loss, parts = losses(out, tip, relief, pixel, cls, radius, tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            count += 1
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            if time.time() > deadline:
                break
        ev = evaluate(net, eval_loader, dev)
        record = {"step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "lr": sched.get_last_lr()[0],
                  "tau": tau, "train_windows": len(train_set), "steps_per_s": count / max(time.time() - t0, 1e-9),
                  "train": {k: v / max(count, 1) for k, v in sums.items()}, "eval": ev}
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        state = {"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                 "best": min(best, ev[key]), "config": cfg}
        torch.save(state, run / "last.pt.partial")
        os.replace(run / "last.pt.partial", run / "last.pt")
        if ev[key] < best:
            best = ev[key]
            torch.save({"model": net.state_dict(), "step": step, "eval": ev, "config": cfg}, run / "best.pt")
        if not quiet:
            print(f"step {step}: train kernel {record['train'].get('kernel', float('nan')):.3f} nm | eval kernel "
                  f"{ev['kernel_nm']:.3f} (nominal {ev['kernel_nominal_nm']:.3f}) nm, bounded {ev['union_nm']:.3f} "
                  f"(nominal {ev['union_nominal_nm']:.3f}) nm, radius MAE "
                  f"{ev['radius_mae_nm']:.2f} nm, class acc {ev['class_acc']:.3f}, {record['steps_per_s']:.1f} "
                  f"steps/s, {len(train_set)} windows", flush=True)
    return record


def _self_check() -> None:
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # open memory maps on Windows
        tmp = Path(tmp)
        data.SHARD = 5
        global TRAIN_LISTS, EVAL_LISTS
        TRAIN_LISTS, EVAL_LISTS = ("train",), ("tune",)
        data.build("train", 0, 10, workers=5, out=tmp / "w")
        data.build("tune", 0, 5, workers=5, out=tmp / "w")
        t0 = time.time()
        r1 = train("t", steps=120, batch=8, lr=1e-3, eval_interval=60, workers=0, folder=tmp / "w",
                   runs=tmp / "runs", quiet=True)
        log = [json.loads(line) for line in (tmp / "runs" / "t" / "log.jsonl").read_text().splitlines()]
        assert [rec["step"] for rec in log] == [60, 120] and (tmp / "runs" / "t" / "best.pt").is_file()
        assert all(math.isfinite(rec["train"]["kernel"]) and math.isfinite(rec["eval"]["kernel_nm"]) for rec in log)
        first, last = log[0]["train"]["kernel"], log[-1]["train"]["kernel"]
        print(f"ok   120 steps in {time.time() - t0:.0f} s: train kernel error {first:.2f} -> {last:.2f} nm; eval "
              f"{r1['eval']['kernel_nm']:.2f} nm (nominal tip {r1['eval']['kernel_nominal_nm']:.2f} nm), "
              f"{r1['eval']['n']} eval windows")
        assert last < first, "training does not reduce the kernel error"
        r2 = train("t", steps=180, batch=8, lr=1e-3, eval_interval=60, workers=0, folder=tmp / "w",
                   runs=tmp / "runs", quiet=True)
        assert r2["step"] == 180, "resume did not continue from the checkpoint"
        print("ok   resume continues at step 120; checkpoint, best model and log written")
        # dense model: trains, its bounded kernel error falls, best.pt is chosen by union_nm
        r3 = train("d", steps=120, batch=8, lr=1e-3, eval_interval=60, workers=0, folder=tmp / "w",
                   runs=tmp / "runs", quiet=True, model="dense")
        logd = [json.loads(line) for line in (tmp / "runs" / "d" / "log.jsonl").read_text().splitlines()]
        assert logd[-1]["train"]["kernel"] < logd[0]["train"]["kernel"], "dense model does not learn"
        assert json.loads((tmp / "runs" / "d" / "config.json").read_text())["model"] == "dense"
        print(f"ok   dense model: train kernel error {logd[0]['train']['kernel']:.2f} -> {logd[-1]['train']['kernel']:.2f} nm "
              f"(bounded), eval {r3['eval']['union_nm']:.2f} nm (nominal tip {r3['eval']['union_nominal_nm']:.2f} nm)")
        # several folders: per list the last folder that has it wins
        data.build("tune", 0, 5, workers=1, out=tmp / "w2")
        both = data.shards(["train", "tune"], f"{tmp / 'w'},{tmp / 'w2'}")
        assert [p.parent.name for p in both] == ["w", "w", "w2"], [str(p) for p in both]
        assert [p.parent.name for p in data.shards(["tune"], f"{tmp / 'w'},{tmp / 'w2'}", union=True)] == ["w", "w2"]
        assert data.shards(["tune"], [tmp / "w2", tmp / "w"])[0].parent.name == "w"
        print("ok   several data folders: each list comes from the last folder that has it")
        # double-tip weighting and a warm start from another run's weights
        m = data.load_meta(data.shards(["train"], tmp / "w"))
        w, mix = mix_weights(m, 0.33)
        if mix["double_visible"]:
            assert abs(mix["double_share_after"] - 0.33) < 0.02 or mix["weight_visible_double"] == 1.0, mix
        r4 = train("d2", steps=60, batch=8, lr=1e-3, eval_interval=60, workers=0, folder=tmp / "w", runs=tmp / "runs",
                   quiet=True, model="dense", double_share=0.33, init=tmp / "runs" / "d" / "best.pt")
        cfg4 = json.loads((tmp / "runs" / "d2" / "config.json").read_text())
        assert cfg4["mix"]["double_share_before"] == mix["double_share_before"] and cfg4["init"]
        print(f"ok   double-tip weighting: {mix}; warm start from another run's best.pt trains "
              f"(eval {r4['eval']['union_nm']:.2f} nm)")
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ap = argparse.ArgumentParser()
        ap.add_argument("name")
        ap.add_argument("--hours", type=float, default=8.0)
        ap.add_argument("--steps", type=int, default=200_000)
        ap.add_argument("--batch", type=int, default=32)
        ap.add_argument("--lr", type=float, default=3e-4)
        ap.add_argument("--workers", type=int, default=6)
        ap.add_argument("--eval-interval", type=int, default=2000)
        ap.add_argument("--model", default="lobes", choices=("lobes", "dense"))
        ap.add_argument("--union-train", action="store_true", help="train lists from every --data folder that has "
                        "them (e.g. both versions of the sparse scenes); evaluation lists still from the last one")
        ap.add_argument("--double-share", type=float, default=None, help="share of double tips among the windows "
                        "with a changed tip, reached by weighting visible double-tip windows (e.g. 0.33)")
        ap.add_argument("--init", default=None, help="checkpoint whose model weights start a new run")
        ap.add_argument("--until", default=None, help="end time YYYY-MM-DDTHH:MM (local); overrides --hours")
        ap.add_argument("--data", default=None, help="window folders, comma-separated; per list the last folder "
                        "that has it wins (default <data>/learned/windows)")
        a = ap.parse_args()
        if a.until:
            import datetime as _dt
            a.hours = max(0.05, (_dt.datetime.fromisoformat(a.until) - _dt.datetime.now()).total_seconds() / 3600)
            print(f"time budget {a.hours:.2f} h (until {a.until})", flush=True)
        train(a.name, hours=a.hours, steps=a.steps, batch=a.batch, lr=a.lr, workers=a.workers,
              eval_interval=a.eval_interval, folder=a.data, model=a.model, union_train=a.union_train,
              double_share=a.double_share, init=a.init)
    else:
        _self_check()
