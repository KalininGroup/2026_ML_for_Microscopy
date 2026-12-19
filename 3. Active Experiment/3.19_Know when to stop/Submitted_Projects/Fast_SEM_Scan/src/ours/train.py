"""Train one view-agnostic carbide U-Net for one fold and one seed.

    python -m ours.train --data data/processed --train-data data/processed_full \
        --fold outer_AsCast --seed 0

outer_<S>: trains on every region of the two specimens other than S.
inner_<S>: trains on the regions of S only.
Folds come from the starter's Dataset.folds(). There is no validation set and no
early stopping: the weights after the last step are the model. Only the training
loss is logged. Output: <out-root>/<fold>/seed<k>/{config.json, train_log.jsonl,
last.pt (during training), final.pt, train_summary.json}, plus one row appended to
<log-dir>/training_log.csv when the run completes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from reliable_sem.core import Dataset

from .augment import PatchSource, make_stream
from .common import (
    CLI_OVERRIDABLE,
    SETTINGS,
    VIEWS,
    LeakageError,
    TrainingAccess,
    atomic_write_json,
    code_sha256,
    git_state,
    index_sha256,
    now_stamps,
    replace_with_retry,
    resolve_fold,
    run_dir,
    sha256_file,
    training_target,
    versions,
    warmup_steps,
)
from .model import build_model, loss_fn, lr_factor

LOG_FIELDS = [
    "fold", "seed", "training_specimens", "steps",
    "start_local", "start_utc", "end_local", "end_utc", "wall_minutes",
    "final_loss", "gpu", "checkpoint", "sha256_final",
    "train_data", "sessions", "active_minutes",
]
# Keys that may differ between a checkpoint and a resumed run (they do not change the model).
RUNTIME_ONLY = {"checkpoint_every", "log_every"}
DEFAULT_LOADER, DEFAULT_WORKERS = "threads", 6


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/processed",
                    help="standard 1024 crops; the folds are taken from here")
    ap.add_argument("--train-data", default="data/processed_full",
                    help="training pixels: full frames (default) or the 1024 crops")
    ap.add_argument("--fold", required=True, help="outer_<specimen> or inner_<specimen>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, help=f"default {SETTINGS['steps']} (override for smoke tests)")
    ap.add_argument("--batch", type=int, help=f"default {SETTINGS['batch']}")
    ap.add_argument("--patch", type=int, help=f"default {SETTINGS['patch']}")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--log-dir", default="logs", help="where training_log.csv is appended")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                    help="continue from last.pt if present (default on)")
    ap.add_argument("--loader", choices=["threads", "workers", "sync"], default=DEFAULT_LOADER,
                    help="where augmentation runs: thread pool in this process (default), "
                         "DataLoader worker processes, or inline")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help="threads or worker processes for augmentation")
    ap.add_argument("--checkpoint-every", type=int, default=None,
                    help=f"default {SETTINGS['checkpoint_every']}; smoke tests only")
    ap.add_argument("--log-every", type=int, default=None,
                    help=f"default {SETTINGS['log_every']}; timing runs only")
    ap.add_argument("--keep-last", action="store_true",
                    help="keep last.pt after final.pt is written (default: delete it, saves ~290 MB)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def fold_settings(args) -> dict:
    settings = dict(SETTINGS)
    for key in CLI_OVERRIDABLE:
        value = getattr(args, key)
        if value is not None:
            if value <= 0:
                raise SystemExit(f"--{key} must be positive")
            settings[key] = int(value)
    return settings


def model_settings(settings: dict) -> dict:
    return {k: v for k, v in settings.items() if k not in RUNTIME_ONLY}


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    replace_with_retry(tmp, path)


def append_log_row(log_dir, row: dict) -> Path:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "training_log.csv"
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})
    return path


def ensure_log_row(final_path: Path, log_dir) -> None:
    """A run killed between writing final.pt and appending its log row gets the row now."""
    sha = sha256_file(final_path)
    path = Path(log_dir) / "training_log.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            if any(r.get("sha256_final") == sha for r in csv.DictReader(f)):
                return
    ck = torch.load(final_path, map_location="cpu", weights_only=False)
    append_log_row(log_dir, {**ck["record"], "sha256_final": sha})
    print(f"appended missing training-log row for {final_path}", flush=True)


def truncate_jsonl(path: Path, step: int) -> None:
    """Drop log lines written after the checkpoint we resume from."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("step", 0) <= step:
            keep.append(line)
    path.write_text("".join(k + "\n" for k in keep), encoding="utf-8")


def load_training_arrays(access: TrainingAccess, settings: dict):
    rois = access.spec.train_rois
    images = {(roi, v): access.image(roi, v) for roi in rois for v in VIEWS}
    targets = {roi: training_target(access.label(roi), settings["band_radius_px"]) for roi in rois}
    loaded = {roi for roi, _ in access.loaded}
    if not loaded <= set(rois):  # belt and braces: TrainingAccess already refuses these
        raise LeakageError(f"loaded non-training regions: {sorted(loaded - set(rois))}")
    return images, targets


def main(argv=None) -> int:
    args = parse_args(argv)
    settings = fold_settings(args)
    steps, batch = settings["steps"], settings["batch"]
    ckpt_every = args.checkpoint_every or settings["checkpoint_every"]
    log_every = args.log_every or settings["log_every"]
    seed = args.seed

    out = run_dir(args.out_root, args.fold, seed)
    out.mkdir(parents=True, exist_ok=True)
    final_path, last_path = out / "final.pt", out / "last.pt"
    jsonl = out / "train_log.jsonl"
    if final_path.exists():
        print(f"{args.fold} seed {seed}: already finished ({final_path})", flush=True)
        ensure_log_row(final_path, args.log_dir)
        return 0
    if not args.resume:
        for p in (last_path, jsonl, out / "config.json"):
            p.unlink(missing_ok=True)

    # Folds from the starter's Dataset.folds(), on the evaluation crops and on the
    # training pixels; the two must agree region for region.
    spec = resolve_fold(Dataset(args.data), args.fold)
    train_ds = Dataset(args.train_data)
    tspec = resolve_fold(train_ds, args.fold)
    if tspec.train_rois != spec.train_rois or tspec.predict_rois != spec.predict_rois:
        raise LeakageError(f"{args.train_data} and {args.data} give different folds for {args.fold}")
    access = TrainingAccess(train_ds, tspec)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t_load = time.perf_counter()
    images, targets = load_training_arrays(access, settings)
    ignore_share = {roi: float((t == 2).mean()) for roi, t in targets.items()}
    print(f"{args.fold} seed {seed}: training specimens {sorted(tspec.train_specimens)}, "
          f"{len(tspec.train_rois)} regions x {len(VIEWS)} views from {args.train_data} "
          f"(loaded in {time.perf_counter() - t_load:.1f} s; ignore band covers "
          f"{100 * min(ignore_share.values()):.1f}-{100 * max(ignore_share.values()):.1f} % of pixels)",
          flush=True)
    source = PatchSource(images, targets, tspec.train_rois, settings, seed)

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    gpu = torch.cuda.get_device_name(dev) if use_cuda else "cpu"
    model = build_model(settings["encoder"], settings["encoder_weights"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    config = {
        "fold": args.fold,
        "kind": tspec.kind,
        "fold_specimen": tspec.specimen,
        "seed": seed,
        "training_specimens": sorted(tspec.train_specimens),
        "excluded_specimens": sorted(tspec.excluded_specimens),
        "training_rois": tspec.train_rois,
        "predict_rois": spec.predict_rois,
        "train_frames_hw": {roi: list(targets[roi].shape) for roi in tspec.train_rois},
        "ignore_share": ignore_share,
        "settings": settings,
        "warmup_steps": warmup_steps(steps),
        "selection": "none: no validation set, no early stopping; the final-step weights are the model",
        "data": str(args.data),
        "data_index_sha256": index_sha256(args.data),
        "train_data": str(args.train_data),
        "train_data_index_sha256": index_sha256(args.train_data),
        "runtime": {"loader": args.loader, "workers": args.workers, "checkpoint_every": ckpt_every,
                    "log_every": log_every, "device": str(dev), "gpu": gpu,
                    "keep_last": args.keep_last},
        "versions": versions(),
        "starter_git": git_state(),
        "code_sha256": code_sha256(),
        "created": now_stamps(),
    }

    step, sessions, active_s = 0, 1, 0.0
    first_start = now_stamps()
    if args.resume and last_path.exists():
        # CPU first: RNG states must stay CPU ByteTensors; the optimiser moves its state
        # to the parameters' device in load_state_dict.
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        old = ck["config"]
        for key in ("fold", "seed", "training_rois", "train_data_index_sha256"):
            if old[key] != config[key]:
                raise SystemExit(f"{last_path} has {key}={old[key]!r}, this run {config[key]!r}; "
                                 "use --no-resume or another --out-root")
        if model_settings(old["settings"]) != model_settings(settings):
            diff = {k: (old["settings"].get(k), v) for k, v in model_settings(settings).items()
                    if old["settings"].get(k) != v}
            raise SystemExit(f"{last_path} was written with other settings {diff}; "
                             "use --no-resume or another --out-root")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        step, sessions = int(ck["step"]), int(ck["sessions"]) + 1
        first_start, active_s = ck["first_start"], float(ck["active_seconds"])
        truncate_jsonl(jsonl, step)
        print(f"resumed from {last_path} at step {step} (session {sessions})", flush=True)
        with jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "resume", "step": step, "time_utc": now_stamps()["utc"]}) + "\n")
    else:
        jsonl.unlink(missing_ok=True)
        atomic_write_json(out / "config.json", config)

    if step >= steps:
        raise SystemExit(f"{last_path} is at step {step} >= {steps} but final.pt is missing")

    def checkpoint(path: Path):
        atomic_torch_save({
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "scaler": scaler.state_dict(), "step": step, "rng": rng_state(), "config": config,
            "sessions": sessions, "first_start": first_start,
            "active_seconds": active_s + time.perf_counter() - session_t0,
        }, path)

    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(dev)
    model.train()
    print(f"training {args.fold} seed {seed}: steps {step}->{steps}, batch {batch}, patch "
          f"{settings['patch']}, lr {settings['lr']}, warm-up {config['warmup_steps']}, "
          f"loader {args.loader} x{args.workers}, device {gpu}", flush=True)
    session_t0 = t_win = time.perf_counter()
    acc = {k: torch.zeros((), device=dev) for k in ("loss", "bce", "dice")}
    n_win, last_loss = 0, float("nan")
    stream = make_stream(source, batch, step, steps, args.loader, args.workers, seed)
    for s_idx, xb, yb in stream:
        if s_idx != step:
            raise RuntimeError(f"data stream out of order: got batch {s_idx}, expected {step}")
        x = torch.from_numpy(xb).to(dev, non_blocking=True)
        y = torch.from_numpy(yb).to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
            logits = model(x)
        loss, parts = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip_norm"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        acc["loss"] += loss.detach()
        acc["bce"] += parts["bce"]
        acc["dice"] += parts["dice"]
        n_win += 1
        if step % log_every == 0 or step == steps:
            vals = {k: float(v.item()) / n_win for k, v in acc.items()}
            if not math.isfinite(vals["loss"]):
                raise FloatingPointError(f"non-finite training loss at step {step}: {vals}")
            dt = time.perf_counter() - t_win
            rec = {"step": step, **{k: round(v, 5) for k, v in vals.items()},
                   "lr": settings["lr"] * lr_factor(step - 1, steps),
                   "steps_per_s": round(n_win / dt, 3),
                   "session_minutes": round((time.perf_counter() - session_t0) / 60, 2),
                   "time_utc": now_stamps()["utc"]}
            if use_cuda:
                rec["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2**20)
                rec["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(dev) / 2**20)
            with jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step:5d}/{steps}  loss {vals['loss']:.4f}  bce {vals['bce']:.4f}  "
                  f"dice {vals['dice']:.4f}  lr {rec['lr']:.2e}  {rec['steps_per_s']:.2f} it/s"
                  + (f"  peak {rec['peak_reserved_mib']} MiB" if use_cuda else ""), flush=True)
            last_loss = vals["loss"]
            acc = {k: torch.zeros((), device=dev) for k in acc}
            n_win, t_win = 0, time.perf_counter()
        if step % ckpt_every == 0 and step < steps:
            checkpoint(last_path)
            print(f"checkpoint {last_path} at step {step}", flush=True)

    if step != steps:
        raise RuntimeError(f"stream ended at step {step}, expected {steps}")
    active_s += time.perf_counter() - session_t0
    end = now_stamps()
    record = {
        "fold": args.fold,
        "seed": seed,
        "training_specimens": ";".join(sorted(tspec.train_specimens)),
        "steps": steps,
        "start_local": first_start["local"],
        "start_utc": first_start["utc"],
        "end_local": end["local"],
        "end_utc": end["utc"],
        "wall_minutes": round((end["epoch"] - first_start["epoch"]) / 60, 2),
        "final_loss": round(last_loss, 5),
        "gpu": gpu,
        "checkpoint": final_path.as_posix(),
        "train_data": str(args.train_data),
        "sessions": sessions,
        "active_minutes": round(active_s / 60, 2),
    }
    atomic_torch_save({"model": model.state_dict(), "step": step, "fold": args.fold, "seed": seed,
                       "settings": settings, "config": config, "record": record}, final_path)
    sha = sha256_file(final_path)
    record["sha256_final"] = sha
    log_path = append_log_row(args.log_dir, record)
    atomic_write_json(out / "train_summary.json", record)
    if not args.keep_last:
        last_path.unlink(missing_ok=True)
    print(f"done: {final_path} sha256 {sha[:16]}... final loss {last_loss:.4f}; "
          f"{record['active_minutes']} min; logged to {log_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
