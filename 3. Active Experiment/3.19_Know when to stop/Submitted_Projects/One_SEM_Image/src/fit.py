"""Train the challenge fits without accessing any test or validation outcome."""

from __future__ import annotations

import argparse
import itertools
import math
import platform
import random
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from area_objective import area_loss
from common import (
    DATA,
    FOLDS,
    PAPER,
    dump,
    read_csv,
    read_json,
    require,
    sha,
    table,
    training_rows,
)
from network import Measurement, block_average, initialise
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional as F

CONFIG = PAPER / "configs/train.json"
VERSION = "trial-v1"


def schedule(stacks: list[int], steps: int, n_fields: int, views: int, seed: int) -> np.ndarray:
    """Balance fields across updates, exhausting each field's images before repeating.

    Args:
        stacks: Training field identifiers in the order of the local tensors.
        steps: Number of fixed optimizer steps.
        n_fields: Number of distinct fields in a minibatch.
        views: Distinct acquisitions of each chosen field.
        seed: Independent, replayable schedule seed.

    Returns:
        An integer array indexed by update, field and (field id, D4 action, image rows).
    """
    fields = np.unique(stacks).tolist()
    ids = {int(i): np.flatnonzero(np.asarray(stacks) == i).tolist() for i in fields}
    require(
        n_fields > 0
        and len(fields) % n_fields == 0
        and 0 < views <= min(map(len, ids.values()))
        and steps > 0,
        "Invalid batch",
    )
    # Use separate transform and acquisition streams so changing the pool preserves field order.
    rf = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 1)
    queues: dict[int, list[int]] = {s: [] for s in fields}
    batches: list[list[list[int]]] = []
    while len(batches) < steps:
        rf.shuffle(fields)
        for start in range(0, len(fields), n_fields):
            batch = []
            for field in fields[start : start + n_fields]:
                q = queues[field]
                if len(q) < views:
                    upcoming = ids[field].copy()
                    rng.shuffle(upcoming)
                    # Move remaining images of the previous cycle behind different images.
                    q.extend(sorted(upcoming, key=lambda i: i in q))
                batch.append([field, int(rf.integers(8)), *q[:views]])
                del q[:views]
            batches.append(batch)
    sched = np.asarray(batches[:steps], dtype=np.int64)
    require(all(len(set(row[2:])) == views for batch in sched for row in batch), "Duplicated peer")
    return sched


def transform(x: Tensor, action: int) -> Tensor:
    """Apply one uniform orientation to an entire group, including the target."""
    return torch.rot90(x.flip(-1) if action >= 4 else x, action % 4, (-1, -2))


def objective(
    logits: Tensor, target: Tensor, groups: Tensor, mode: str, conf: dict[str, Any]
) -> Tensor:
    """Evaluate equal-weight pixel CE and soft Dice with optional area supervision."""
    logits = logits.float()
    binary = torch.stack([1 - target, target], 1)
    ce = -(binary * F.log_softmax(logits, dim=1)).sum(1).mean()
    prob = logits.softmax(1)
    axes = (0, 2, 3)
    dice = ((2 * (prob * binary).sum(axes) + 1e-6) / ((prob + binary).sum(axes) + 1e-6)).mean()
    loss = ce + conf["dice_weight"] * (1 - dice)
    if mode == "area":
        groups = torch.arange(target.shape[0], device=target.device)
    elif mode == "base":
        return loss
    elif mode != "pair":
        raise ValueError(mode)
    return loss + area_loss(logits, target, groups) * conf["area_weight"]


def configure(seed: int) -> None:
    """Use a fixed RNG and avoid data-dependent backend autotuning."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def train(
    net: Measurement,
    mode: str,
    x: Tensor,
    y: Tensor,
    plan: np.ndarray,
    conf: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fine-tune at a fixed update count, recording every training loss and rate.

    Args:
        net: Initialised encoder and decoder.
        mode: Base, direct area or paired supervision.
        x: Training images [N,H,W] pooled to the model grid.
        y: Training targets [F,H,W] indexed by contiguous local group index.
        plan: Batch schedule from schedule().
        conf: Fixed optimizer settings.

    Returns:
        The complete training ledger.
    """
    device = x.device
    enc = list(net.encoder().parameters())
    eids = {id(p) for p in enc}
    heads = [p for p in net.parameters() if id(p) not in eids]
    rates = [conf["head_lr"], conf["encoder_lr"]]
    opt = torch.optim.AdamW(
        [{"params": heads}, {"params": enc}],
        lr=rates[0],
        weight_decay=conf["weight_decay"],
        fused=True,
    )
    net.train()
    steps, fields, width = plan.shape
    warm = min(conf["warmup"], steps)
    views = width - 2
    indices = torch.as_tensor(plan[:, :, 2:].copy(), device=device)
    groups = torch.arange(fields, device=device).repeat_interleave(views)
    scores = torch.zeros((steps, 2), device=device)
    log = []
    for step, group in enumerate(plan):
        fraction = (step - warm) / max(1, steps - 1 - warm)
        mult = (
            (step + 1) / warm
            if step < warm
            else (
                conf["min_multiplier"]
                + (1 - conf["min_multiplier"]) * (1 + math.cos(math.pi * fraction)) / 2
            )
        )
        for params, rate in zip(opt.param_groups, rates, strict=True):
            params["lr"] = rate * mult
        crops = []
        masks = []
        for i, row in enumerate(group):
            field, action = int(row[0]), int(row[1])
            crops.append(transform(x.index_select(0, indices[step, i]), action))
            masks.append(transform(y[field], action).expand(views, -1, -1))
        images, labels = torch.cat(crops)[:, None], torch.cat(masks)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=conf["precision"] == "bf16_autocast"
        ):
            logits = net(images)
        loss = objective(logits, labels, groups, mode, conf)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), conf["gradient_clip"])
        opt.step()
        scores[step, 0] = loss.detach()
        scores[step, 1] = norm
        if (step + 1) % 64 == 0 or step + 1 == steps:
            require(bool(torch.isfinite(scores[: step + 1]).all()), "Non-finite training ledger")
        log.append({"step": step + 1, "factor": mult})
    require(
        all(
            bool(ok)
            for ok in torch.stack([p.isfinite().all() for p in net.state_dict().values()]).tolist()
        ),
        "Nonfinite final weights",
    )
    for record, (value, norm_value) in zip(log, scores.cpu().tolist(), strict=True):
        record.update(loss=value, grad_norm=norm_value)
    return log


def tensors(data: Path, rows: list[dict[str, str]], side: int) -> tuple[Tensor, Tensor, list[int]]:
    """Load only samples with training IDs. Pool all binary labels exactly as image blocks."""
    images = np.load(data / "images.npy", mmap_mode="r")
    masks = np.load(data / "masks.npy", mmap_mode="r")
    stacks = sorted({int(r["stack"]) for r in rows})
    arr = [stacks.index(int(r["stack"])) for r in rows]
    m = block_average(torch.from_numpy(masks[stacks]).cuda(), side)
    ids = [int(r["row"]) for r in rows]
    values = []
    for start in range(0, len(ids), 32):
        v = torch.from_numpy(images[ids[start : start + 32]]).cuda()
        values.append(block_average(v, side) / 255.0)
    return torch.cat(values), m, arr


def run_trial(
    args: argparse.Namespace,
    arm: str,
    pool: str,
    fold: str,
    seed: int,
    pin: dict[str, str],
    cfg: dict[str, Any],
    inventory: list[dict[str, str]],
) -> None:
    """Create one immutable fit, or verify its complete outputs before resuming."""
    arch, mode = arm.split("_")
    start = time.monotonic()
    name = f"{arm}-{pool}-train{fold}-s{seed}"
    path = args.out / name
    selected = training_rows(inventory, fold, pool)
    info = {
        "schema": VERSION,
        "arm": arm,
        "pool": pool,
        "fold": fold,
        "seed": seed,
        "train_ids": [int(r["image_id"]) for r in selected],
        "pins": pin,
        "encoder_sha256": cfg["initial"][arch]["sha256"],
        "smoke_steps": args.smoke_steps,
    }
    if path.exists():
        require(
            args.resume and (path / "complete.json").is_file(), f"Existing or interrupted: {path}"
        )
        saved = read_json(path / "complete.json")
        require(
            saved["trial"] == info
            and set(saved["outputs"]) == {"train.csv", "schedule.npy", "weights.safetensors"}
            and all(sha(path / k) == h for k, h in saved["outputs"].items()),
            "Resume mismatch",
        )
        print("Verified", name, flush=True)
        return
    require(
        shutil.disk_usage(args.out).free > args.reserve_gib * 2**30 + 300_000_000, "Disk reserve"
    )
    configure(seed)
    torch.cuda.reset_peak_memory_stats()
    net = initialise(arch, cfg, args.weights).cuda()
    if args.smoke_steps:
        smoke = cfg["inputs"]["side"]
        x = torch.rand(16, smoke, smoke, device="cuda")
        y = (x[::4] > 0.6).float()
        stacks = [i // 4 for i in range(16)]
        info["train_ids"] = []
    else:
        x, y, stacks = tensors(args.data, selected, cfg["inputs"]["side"])
    plan = schedule(
        stacks,
        args.smoke_steps or cfg["optimizer"]["updates"],
        cfg["inputs"]["fields_per_update"],
        cfg["inputs"]["views_per_field"],
        seed,
    )
    if not args.smoke_steps:
        require(
            set(plan[:, :, 2:].ravel().tolist()) == set(range(len(stacks))),
            "Some training acquisitions unused",
        )
    torch.cuda.synchronize()
    begin = time.monotonic()
    logs = train(net, mode, x, y, plan, cfg["optimizer"])
    torch.cuda.synchronize()
    elapsed = time.monotonic() - begin
    print(
        name,
        len(logs),
        round(elapsed, 2),
        "s",
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "GiB",
        flush=True,
    )
    if args.smoke_steps:
        return
    staging = args.out / ("partial-" + name)
    staging.mkdir()
    table(staging / "train.csv", logs)
    np.save(staging / "schedule.npy", plan)
    save_file(
        {k: v.detach().contiguous().cpu() for k, v in net.state_dict().items()},
        staging / "weights.safetensors",
    )
    outputs = {k: sha(staging / k) for k in ("train.csv", "schedule.npy", "weights.safetensors")}
    dump(
        staging / "complete.json",
        {
            "trial": info,
            "outputs": outputs,
            "fit_seconds": elapsed,
            "total_seconds": time.monotonic() - start,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "python": platform.python_version(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "initial_lr": cfg["optimizer"],
        },
    )
    staging.rename(path)


def main() -> None:
    """Run a bounded, disjoint shard without scoring any held-out image."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=PAPER / "weights")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--pools", nargs="+")
    p.add_argument("--folds", nargs="+", default=FOLDS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--max-seconds", type=float, required=True)
    p.add_argument("--reserve-gib", type=float, default=9)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    require(
        torch.cuda.is_available() and args.max_seconds > 0 and args.smoke_steps >= 0,
        "CUDA and positive budgets required",
    )
    cfg = read_json(CONFIG)
    pin = {"config": sha(CONFIG)}
    inv = read_csv(args.data / "inventory.csv")
    arms = args.arms or cfg["arms"]
    pools = args.pools or cfg["pools"]
    seeds = args.seeds or cfg["inputs"]["seed_list"]
    for selected, allowed in (
        (arms, cfg["arms"]),
        (pools, cfg["pools"]),
        (seeds, cfg["inputs"]["seed_list"]),
        (args.folds, FOLDS),
    ):
        require(
            set(selected) <= set(allowed) and len(selected) == len(set(selected)),
            "Undeclared inputs",
        )
    args.out.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    for arm, pool, fold, seed in itertools.product(arms, pools, args.folds, seeds):
        if time.monotonic() - t0 >= args.max_seconds:
            raise TimeoutError("Fit budget exceeded at trial boundary. Resume in the same folder.")
        run_trial(args, arm, pool, fold, seed, pin, cfg, inv)
    print("Shard complete", flush=True)


if __name__ == "__main__":
    main()
