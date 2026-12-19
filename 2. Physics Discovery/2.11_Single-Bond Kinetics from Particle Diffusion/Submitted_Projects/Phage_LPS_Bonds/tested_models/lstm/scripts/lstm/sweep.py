"""Successive-halving hyperparameter sweep for the LSTM bond model (CPU only).

Trains many instances of the best model (cell=lstm, head=k) with different
hyperparameters and keeps only the most promising ones, using successive
halving: every config starts with a small epoch budget, the worst 1/eta are
eliminated, and the survivors get a bigger budget and resume from their last
checkpoint (no compute is wasted). Each instance is checkpointed every
--checkpoint-every epochs and evaluated on a held-out movie (LOOV by default).
After the sweep, the summary ranks every config at every checkpoint epoch and
best.json keeps the winner.

Parallelism is across processes, not threads: a single LSTM run does not speed
up with many threads (measured ~25 s/epoch at 1 thread, ~12 s at 4, worse at
8), so we run one process per (config, fold) with a single thread each.

Round schedule for the defaults (checkpoint_every=10, max_epochs=40, eta=2,
32 configs, 3 LOOV folds):
    round 0: 32 configs, epochs 1-10,   ~37.5k samples per config
    round 1: 16 configs, epochs 11-20,  ~75k samples per config
    round 2:  8 configs, epochs 21-40,  150k samples per config
Training samples scale with the round budget (max_samples * budget /
max_epochs); resuming a checkpoint on a larger sample set is still valid
training (the subsample differs across rounds by design).

Results are crash-resistant: the summaries (summary_per_fold.csv,
summary_by_epoch.csv, best.json) are rewritten after every finished job and
each fold record at every checkpoint, so a job cut short by SLURM still
leaves usable results on disk. Jobs run expensive-first. The data root is
the P1_DATOS env var or the repo's data/ folder.

Usage (from the repo root):
    uv run python -m scripts.lstm.sweep --configs 32 --procs 64
    # quick single-fold check:
    uv run python -m scripts.lstm.sweep --configs 6 --max-epochs 6 \
        --checkpoint-every 3 --folds 1 --procs 6 --max-samples 20000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from .config import ModelConfig
from .data import TrackLoader
from .dataset import FEAT_COLS, cached_features
from .model import BondSeqModel

ROOT = Path(__file__).resolve().parents[2]
BOND_MOVIES = ["8PXAOX", "BWPU3Z", "9HV39E"]  # examples_bonds, all N=6
N_CLASSES = 6  # bonds 1..6 -> classes 0..5

# Hyperparameter search space. cell=lstm and head=k are fixed (best model).
SEARCH_SPACE = {
    "hidden": [32, 64, 128, 256],
    "layers": [1, 2],
    "window": [16, 32, 64],
    "dropout": [0.0, 0.1, 0.2],
    "bidirectional": [True, False],
    "lr": [3e-4, 1e-3, 3e-3],
}


def make_configs(n: int, seed: int, align: str) -> list[dict]:
    """Random search: sample n distinct hyperparameter configs.

    Sampling is without repetition (a repeated config would be trained twice
    for nothing). With align="center" the net is always bidirectional: a
    unidirectional net read at the centre frame never sees the future.
    """
    rng = np.random.default_rng(seed)
    configs: list[dict] = []
    seen: set[str] = set()
    attempts = 0
    while len(configs) < n and attempts < 100 * n:
        attempts += 1
        model = {
            "cell": "lstm",
            "head": "k",
            "align": align,
            "hidden": int(rng.choice(SEARCH_SPACE["hidden"])),
            "layers": int(rng.choice(SEARCH_SPACE["layers"])),
            "window": int(rng.choice(SEARCH_SPACE["window"])),
            "dropout": float(rng.choice(SEARCH_SPACE["dropout"])),
            "bidirectional": True
            if align == "center"
            else bool(rng.choice(SEARCH_SPACE["bidirectional"])),
        }
        lr = float(rng.choice(SEARCH_SPACE["lr"]))
        key = json.dumps([model, lr], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        configs.append(
            {
                "id": f"c{len(configs):03d}",
                "model": model,
                "lr": lr,
                "batch_size": 256,
            }
        )
    if len(configs) < n:
        print(f"search space exhausted: {len(configs)} distinct configs (asked {n})")
    return configs


def make_budgets(checkpoint_every: int, max_epochs: int) -> list[int]:
    """Geometric epoch budgets for the halving rounds, ending at max_epochs."""
    budgets = []
    b = checkpoint_every
    while b < max_epochs:
        budgets.append(b)
        b *= 2
    budgets.append(max_epochs)
    return budgets


def worker_init() -> None:
    """Each worker uses a single thread; parallelism is across processes."""
    torch.set_num_threads(1)


def job_cost(job: dict) -> int:
    """Rough per-epoch cost proxy: hidden^2 * layers * window."""
    m = job["model"]
    return m["hidden"] ** 2 * m["layers"] * m["window"]


def write_fold_json(
    ckpt_dir: Path, job_id: str, fold: int, new_rows: list[dict]
) -> None:
    """Append checkpoint rows to the per-fold record (survives across rounds).

    Written at every checkpoint, so a job cut short by SLURM still leaves its
    metrics on disk.
    """
    fold_json = ckpt_dir / f"fold{fold}.json"
    prior = (
        json.loads(fold_json.read_text())
        if fold_json.exists()
        else {"id": job_id, "fold": fold, "checkpoints": []}
    )
    prior["checkpoints"].extend(new_rows)
    fold_json.write_text(json.dumps(prior, indent=2))


def movie_arrays(
    feats: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-position arrays of a movie, in the same order as make_windows.

    Returns F (n, n_features) float32, bonds (n,), and for each position the
    global row index of its track's first and last row (n,), (n,). Windows are
    then gathered by index (gather_windows) instead of materialising every
    window of every position, which would cost ~1-2 GB per process at W=64
    (too much for 64 workers).
    """
    Fs, bs, starts, ends = [], [], [], []
    offset = 0
    for _key, g in feats.group_by("track_id", maintain_order=True):
        g = g.sort("frame")
        n = len(g)
        Fs.append(g.select(FEAT_COLS).to_numpy().astype(np.float32))
        bs.append(g["bonds"].to_numpy().astype(np.int64))
        starts.append(np.full(n, offset, dtype=np.int64))
        ends.append(np.full(n, offset + n - 1, dtype=np.int64))
        offset += n
    return (
        np.concatenate(Fs),
        np.concatenate(bs),
        np.concatenate(starts),
        np.concatenate(ends),
    )


def gather_windows(
    F: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    idx: np.ndarray,
    W: int,
    align: str = "end",
) -> np.ndarray:
    """Windows of W frames around each position in idx, shape (len(idx), W, f).

    align="end": the window ends at the position (identical to make_windows).
    align="center": the position sits at index W//2 (W//2 frames before it,
    W - W//2 - 1 after). Rows outside the track are padded by repeating the
    track's first (before) or last (after) row, never mixing tracks.
    """
    if align == "center":
        offsets = np.arange(-(W // 2), W - W // 2)
    else:
        offsets = np.arange(-W + 1, 1)
    rows = idx[:, None] + offsets
    rows = np.clip(rows, starts[idx][:, None], ends[idx][:, None])
    return F[rows]


def evaluate(
    model: BondSeqModel,
    F: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    bonds: np.ndarray,
    W: int,
    align: str,
    device: torch.device,
    batch: int,
) -> tuple[float, float]:
    """Batched argmax prediction on the held-out movie; returns (exact, mae).

    The batch is kept small (default 1024): the LSTM output is
    batch x W x 2*hidden, and 8192 windows of a hidden=256, 2-layer, W=64 net
    asked for 2.7 GB per call (CUDA OOM with 4 workers per GPU).
    """
    preds = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(F), batch):
            idx = np.arange(start, min(start + batch, len(F)))
            xb = gather_windows(F, starts, ends, idx, W, align)
            out = model(torch.from_numpy(xb).to(device))
            preds.append(out.argmax(dim=1).cpu().numpy() + 1)
    d = np.abs(np.concatenate(preds) - bonds)
    return float((d == 0).mean()), float(d.mean())


def train_one(job: dict) -> dict:
    """Train one (config, fold) instance for this round; returns its metrics.

    If start_epoch > 0 the run resumes from the checkpoint saved at that epoch
    (previous round) and trains up to job["epochs"] (this round's budget).
    """
    model_cfg = ModelConfig(**job["model"])
    ckpt_dir = Path(job["outdir"]) / "checkpoints" / job["id"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # "cpu" on the cluster (no GPU); "cuda:<i>" when run with --device cuda.
    device = torch.device(job.get("device", "cpu"))
    if device.type == "cuda":
        # Without this every worker also opens a context (~100 MB) on GPU 0.
        torch.cuda.set_device(device)

    # Cached per-position features; windows are gathered by index (low memory).
    loader = TrackLoader()
    W = model_cfg.window
    align = model_cfg.align
    arrays = {
        m: movie_arrays(cached_features(loader, m, "examples_bonds"))
        for m in BOND_MOVIES
    }

    # LOOV split: hold out BOND_MOVIES[fold], train on the other two.
    held = BOND_MOVIES[job["fold"]]
    train_ids = [m for m in BOND_MOVIES if m != held]
    F_tr, b_tr, s_tr, e_tr, base = [], [], [], [], 0
    for m in train_ids:
        F, b, s, e = arrays[m]
        F_tr.append(F)
        b_tr.append(b)
        s_tr.append(s + base)  # track bounds shifted into the concatenation
        e_tr.append(e + base)
        base += len(F)
    F_train = np.concatenate(F_tr)
    b_train = np.concatenate(b_tr)
    s_train = np.concatenate(s_tr)
    e_train = np.concatenate(e_tr)
    F_v, bonds_v, s_v, e_v = arrays[held]

    # Subsample the training positions to control cost (scales with the round
    # budget); same indices as subsampling the full window array.
    n_train = len(F_train)
    if n_train > job["max_samples"]:
        idx = np.random.default_rng(job["seed"]).choice(
            n_train, job["max_samples"], replace=False
        )
    else:
        idx = np.arange(n_train)
    Xtr = gather_windows(F_train, s_train, e_train, idx, W, align)
    ytr = b_train[idx] - 1  # head k: class 0..N-1

    torch.manual_seed(job["seed"])
    model = BondSeqModel(model_cfg, Xtr.shape[2], N_CLASSES).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
    start = job.get("start_epoch", 0)
    if start > 0:
        ckpt_path = ckpt_dir / f"fold{job['fold']}_e{start:03d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing checkpoint to resume: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        # Restore Adam's moments too, so a resumed run continues the same
        # optimisation instead of restarting the optimizer every round.
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
    loss_fn = nn.CrossEntropyLoss()
    # Training set fits on the device (150k x 64 x 4 float32 ~ 150 MB at most).
    Xt = torch.from_numpy(Xtr).to(device)
    Yt = torch.from_numpy(ytr).to(device)

    results = []
    for epoch in range(start + 1, job["epochs"] + 1):
        model.train()
        # Permutation from the global (seeded, CPU) RNG, then moved to device.
        perm = torch.randperm(len(Xt)).to(device)
        for batch_start in range(0, len(Xt), job["batch_size"]):
            idx = perm[batch_start : batch_start + job["batch_size"]]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), Yt[idx]).backward()
            opt.step()
        # Checkpoint on multiples of checkpoint_every and always at the round
        # budget, so every round boundary has a ranked checkpoint.
        if epoch % job["checkpoint_every"] == 0 or epoch == job["epochs"]:
            exact, mae = evaluate(
                model, F_v, s_v, e_v, bonds_v, W, align, device, job["eval_batch"]
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "config": job["model"],
                    "fold": job["fold"],
                    "epoch": epoch,
                    "exact": exact,
                    "mae": mae,
                },
                ckpt_dir / f"fold{job['fold']}_e{epoch:03d}.pt",
            )
            results.append({"epoch": epoch, "exact": exact, "mae": mae})
            write_fold_json(ckpt_dir, job["id"], job["fold"], results[-1:])
            print(
                f"[{job['id']} fold{job['fold']}] epoch {epoch}: "
                f"exact={exact:.3f} mae={mae:.3f}",
                flush=True,
            )

    return {"id": job["id"], "fold": job["fold"], "checkpoints": results}


def select_survivors(
    results: list[dict],
    budget: int,
    eta: float,
    configs: list[dict],
    n_folds: int,
) -> list[dict]:
    """Keep the top 1/eta configs by mean exact (tie: lower mae) at the budget.

    Only configs with all n_folds evaluated at the budget compete: a config
    with a failed fold would be averaged over easier/harder movies only.
    """
    by_id = {c["id"]: c for c in configs}
    rows = [
        {"id": r["id"], "exact": c["exact"], "mae": c["mae"]}
        for r in results
        for c in r["checkpoints"]
        if c["epoch"] == budget
    ]
    if not rows:
        raise SystemExit(f"no checkpoints at epoch {budget}")
    df = pl.DataFrame(rows)
    ranked = (
        df.group_by("id")
        .agg(
            pl.col("exact").mean().alias("mean_exact"),
            pl.col("mae").mean().alias("mean_mae"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") == n_folds)
        .sort(["mean_exact", "mean_mae"], descending=[True, False])
    )
    if ranked.is_empty():
        raise SystemExit(f"no config completed all {n_folds} folds at epoch {budget}")
    n_keep = max(1, int(len(ranked) / eta))
    return [by_id[r["id"]] for r in ranked.head(n_keep).to_dicts()]


def aggregate(results: list[dict], outdir: Path) -> dict:
    """Rank configs at every checkpoint epoch and save the overall winner."""
    rows = [
        {
            "id": r["id"],
            "fold": r["fold"],
            "epoch": c["epoch"],
            "exact": c["exact"],
            "mae": c["mae"],
        }
        for r in results
        for c in r["checkpoints"]
    ]
    if not rows:
        raise SystemExit("no checkpoints produced")
    df = pl.DataFrame(rows)
    df.write_csv(outdir / "summary_per_fold.csv")

    # Mean across folds per (config, checkpoint epoch), best exact first.
    by_epoch = (
        df.group_by("id", "epoch")
        .agg(
            pl.col("exact").mean().alias("mean_exact"),
            pl.col("mae").mean().alias("mean_mae"),
            pl.len().alias("n_folds"),
        )
        .sort(["mean_exact", "mean_mae"], descending=[True, False])
    )
    by_epoch.write_csv(outdir / "summary_by_epoch.csv")

    best = by_epoch.row(0, named=True)
    best_payload = {
        "id": best["id"],
        "epoch": int(best["epoch"]),
        "mean_exact": float(best["mean_exact"]),
        "mean_mae": float(best["mean_mae"]),
        "n_folds": int(best["n_folds"]),
    }
    (outdir / "best.json").write_text(json.dumps(best_payload, indent=2))
    return best_payload


def run_sweep(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    (outdir / "checkpoints").mkdir(parents=True, exist_ok=True)

    # Pre-build the feature cache once, before forking workers (outputs/ is
    # gitignored, so the cluster starts without it; this avoids every worker
    # racing to rebuild the same cache). Requires data/ to be present.
    loader = TrackLoader()
    for m in BOND_MOVIES:
        cached_features(loader, m, "examples_bonds")

    configs = make_configs(args.configs, args.seed, args.align)
    (outdir / "configs.json").write_text(json.dumps(configs, indent=2))

    budgets = make_budgets(args.checkpoint_every, args.max_epochs)
    folds = list(range(args.folds))  # 3 = LOOV over the 3 bond movies; 1 = quick check

    # Workers always start with spawn: CUDA does not work in forked workers, and
    # forking after polars has started its thread pool (the cache step above)
    # can deadlock the children. Spawn costs ~1-2 s per worker (re-import).
    mp_ctx = multiprocessing.get_context("spawn")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but no CUDA GPU is visible")
        n_gpus = args.gpus or torch.cuda.device_count()
        print(f"device: cuda, {n_gpus} GPU(s), {args.procs} workers")
    else:
        n_gpus = 0
        print(f"device: cpu, {args.procs} workers")

    active = configs
    prev_budget = 0
    results: list[dict] = []
    failed: list[dict] = []
    t0 = time.time()
    for r, budget in enumerate(budgets):
        n_samples = max(1, args.max_samples * budget // args.max_epochs)
        jobs = [
            {
                **cfg,
                "fold": fold,
                "start_epoch": prev_budget,
                "epochs": budget,
                "checkpoint_every": args.checkpoint_every,
                "max_samples": n_samples,
                "eval_batch": args.eval_batch,
                "seed": args.seed,
                "outdir": str(outdir),
            }
            for cfg in active
            for fold in folds
        ]
        # Expensive configs first, so the long jobs do not land in the last wave.
        jobs.sort(key=job_cost, reverse=True)
        # Round-robin over the visible GPUs (balances the expensive jobs too).
        for i, job in enumerate(jobs):
            job["device"] = f"cuda:{i % n_gpus}" if n_gpus else "cpu"
        print(
            f"round {r}: {len(active)} configs x {len(folds)} folds = {len(jobs)} jobs, "
            f"epochs {prev_budget + 1}-{budget}, {n_samples} samples, procs={args.procs}"
        )
        with ProcessPoolExecutor(
            max_workers=args.procs, initializer=worker_init, mp_context=mp_ctx
        ) as ex:
            futures = {ex.submit(train_one, job): job for job in jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:  # noqa: BLE001 - one job must not kill the sweep
                    # A failed job (e.g. CUDA OOM) is logged and skipped; the
                    # other jobs keep running and their results are kept.
                    failed.append(
                        {
                            "id": job["id"],
                            "fold": job["fold"],
                            "round": r,
                            "device": job["device"],
                            "error": f"{type(exc).__name__}: {exc}"[:500],
                        }
                    )
                    (outdir / "failed.json").write_text(json.dumps(failed, indent=2))
                    print(
                        f"[{job['id']} fold{job['fold']}] FAILED: "
                        f"{type(exc).__name__}: {str(exc)[:200]}",
                        flush=True,
                    )
                    continue
                # Incremental summary: if SLURM cuts the job, what is on disk
                # so far is still usable (summaries rewritten after each job).
                aggregate(results, outdir)

        if failed:
            print(f"round {r}: {len(failed)} failed jobs so far (see failed.json)")
        if r < len(budgets) - 1:
            active = select_survivors(results, budget, args.eta, configs, len(folds))
            print(
                f"round {r}: kept {len(active)} configs for the next round "
                f"(budget {budget} -> {budgets[r + 1]})"
            )
        prev_budget = budget

    best = aggregate(results, outdir)
    print(f"\ndone in {time.time() - t0:.0f}s")
    print(
        f"best config: {best['id']} @ epoch {best['epoch']}  "
        f"mean_exact={best['mean_exact']:.3f} mean_mae={best['mean_mae']:.3f}"
    )
    print(f"summary: {outdir / 'summary_by_epoch.csv'}  best: {outdir / 'best.json'}")


def parse_args() -> argparse.Namespace:
    default_procs = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or min(
        16, os.cpu_count() or 4
    )
    p = argparse.ArgumentParser(description="Successive-halving LSTM sweep (CPU).")
    p.add_argument(
        "--configs", type=int, default=32, help="number of configs to sample"
    )
    p.add_argument(
        "--max-epochs", type=int, default=40, help="final epoch budget per instance"
    )
    p.add_argument(
        "--checkpoint-every", type=int, default=10, help="checkpoint interval"
    )
    p.add_argument(
        "--eta", type=float, default=2.0, help="halving factor (keep top 1/eta)"
    )
    p.add_argument(
        "--folds", type=int, default=3, help="LOOV folds (3) or 1 for a quick check"
    )
    p.add_argument(
        "--procs", type=int, default=default_procs, help="parallel worker processes"
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=150_000,
        help="full-budget training subsample (scaled down in early rounds)",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="cpu (cluster default) or cuda (jobs spread over the visible GPUs)",
    )
    p.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="GPUs to use with --device cuda (0 = all visible)",
    )
    p.add_argument(
        "--align",
        choices=["center", "end"],
        default="center",
        help="labelled position in the window: center (sees past and future) "
        "or end (past only, the original design)",
    )
    p.add_argument(
        "--eval-batch",
        type=int,
        default=1024,
        help="windows per evaluation batch (large values can run out of GPU memory)",
    )
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument(
        "--outdir", type=str, default=str(ROOT / "outputs" / "lstm" / "sweep")
    )
    return p.parse_args()


def main() -> None:
    run_sweep(parse_args())


if __name__ == "__main__":
    main()
