"""Isolate repeated forward and backward variation on one unchanged training batch."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

import fit
import torch
from common import DATA, PAPER, dump, read_csv, require, sha, training_rows
from network import initialise
from trials import CFG, SEEDS, pins

ARM = "aloe_pair"
FOLD = "01"


def digest(tensor: torch.Tensor) -> str:
    """Hash contiguous raw storage bytes, including bfloat16 data."""
    return hashlib.sha256(
        tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
    ).hexdigest()


def checkpoint(model: torch.nn.Module, *, gradients: bool) -> str:
    """Bind the entire gradient or parameter vector, including unused parameters."""
    result = hashlib.sha256()
    for name, p in model.named_parameters():
        v = p.grad if gradients else p
        result.update(name.encode())
        result.update(("none" if v is None else digest(v)).encode())
    return result.hexdigest()


def first_backward(data: Path, weights: Path) -> dict[str, Any]:
    """Exercise the actual first backward pass with explicit input, loss and gradient checks."""
    fit.configure(SEEDS[0])
    model = initialise("aloe", CFG, weights).cuda()
    model.train()
    rows = training_rows(read_csv(data / "inventory.csv"), FOLD, "compact")
    x, y, stacks = fit.tensors(data, rows, 256)
    batch = fit.schedule(stacks, 384, 2, 4, SEEDS[0])[0]
    images = []
    masks = []
    for group in batch:
        f, a = int(group[0]), int(group[1])
        idx = torch.as_tensor(group[2:].copy(), device="cuda")
        images.append(fit.transform(x.index_select(0, idx), a))
        masks.append(fit.transform(y[f], a).expand(4, -1, -1))
    u, v = torch.cat(images)[:, None], torch.cat(masks)
    groups = torch.arange(2, device="cuda").repeat_interleave(4)
    start = checkpoint(model, gradients=False)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(u)
    loss = fit.objective(logits, v, groups, "pair", CFG["optimizer"])
    loss.backward()
    gradients = checkpoint(model, gradients=True)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["optimizer"]["gradient_clip"])
    return {
        "init": start,
        "images": digest(u),
        "masks": digest(v),
        "logits": digest(logits),
        "loss": loss.item(),
        "gradients": gradients,
        "grad_norm": norm.item(),
    }


def run(args: argparse.Namespace) -> None:
    """Compare two independent initialisations with the original or stricter Torch settings."""
    require(
        not args.out.exists() and torch.cuda.is_available(),
        "Use a fresh output directory with CUDA",
    )
    args.out.mkdir(parents=True)
    condition = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(),
        "deterministic": args.strict,
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "method": ARM,
        "fold": FOLD,
        "seed": SEEDS[0],
    }
    dump(args.out / "condition.json", condition)
    if args.strict:
        require(
            condition["cublas"] == ":4096:8",
            "Strict run requires CUBLAS_WORKSPACE_CONFIG=:4096:8 at launch",
        )
    torch.use_deterministic_algorithms(args.strict)
    fixed = pins()
    samples = []
    for _ in range(2):
        result = first_backward(DATA, args.weights)
        samples.append(result)
    eq = {k: samples[0][k] == samples[1][k] for k in samples[0]}
    require(all(eq[k] for k in ("images", "init", "masks")), "Input drift")
    dump(args.out / "backward.json", {"measurements": samples, "identical": eq})
    print(eq, flush=True)
    if args.train:
        require(
            args.strict and all(eq.values()), "Only repeat full runs after an exact strict check"
        )
        for i in range(2):
            dest = args.out / f"strict-{i}"
            dest.mkdir()
            g = argparse.Namespace(
                out=dest,
                data=DATA,
                weights=args.weights,
                resume=False,
                smoke_steps=0,
                reserve_gib=10,
            )
            fit.run_trial(
                g,
                ARM,
                "compact",
                FOLD,
                SEEDS[0],
                {**fixed, "numerics": sha(args.out / "condition.json")},
                CFG,
                read_csv(DATA / "inventory.csv"),
            )
        prefix = f"{ARM}-compact-train{FOLD}-s{SEEDS[0]}"
        checks = {
            name: [sha(args.out / f"strict-{i}" / prefix / name) for i in range(2)]
            for name in ("train.csv", "schedule.npy", "weights.safetensors")
        }
        dump(
            args.out / "full.json",
            {"hashes": checks, "all_equal": all(a == b for a, b in checks.values())},
        )
        print("Full repeat matched", all(a == b for a, b in checks.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=PAPER / "weights")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--train", action="store_true")
    run(p.parse_args())
