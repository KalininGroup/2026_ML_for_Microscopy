"""Cache probability maps of one trained model on the regions it did not train on.

    python -m ours.predict --data data/processed --fold outer_AsCast --seed 0

outer_<S>: the four regions of S (the held-out specimen).
inner_<S>: the eight regions of the other two specimens (cross-fitted predictions).
All four views of each. For every (region, view) the 1024 crop is z-scored over
itself, predicted under 8 test-time transforms (4 rotations x horizontal flip),
mapped back, and the sigmoid probabilities are averaged.

Writes <cache-root>/<fold>/seed<k>/<roi>__<view>.npy (float16, crop shape) and
meta.json (written last; its presence with a matching checkpoint sha256 marks the
cache as complete). This module never opens a label file.
"""

from __future__ import annotations

import argparse
import io
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from reliable_sem.core import Dataset

from .common import (
    VIEWS,
    atomic_write_bytes,
    atomic_write_json,
    cache_dir,
    code_sha256,
    index_sha256,
    normalise_whole,
    now_stamps,
    resolve_fold,
    run_dir,
    sha256_file,
)
from .model import build_model

# Member m = 2*k + flip: input is rot90(fliplr(x) if flip else x, k); output is mapped back.
TTA = tuple((k, flip) for k in range(4) for flip in (False, True))
THRESHOLDS = (0.4, 0.5, 0.6)


def forward_transform(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, k, dims=(-2, -1))


def inverse_transform(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    x = torch.rot90(x, -k, dims=(-2, -1))
    if flip:
        x = torch.flip(x, dims=(-1,))
    return x


def padded_logits(model_fn, x: torch.Tensor, multiple: int = 32) -> torch.Tensor:
    """Reflect-pad bottom/right to a multiple of 32 (a no-op for 1024 and 640), run, crop back."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return model_fn(x)[..., :h, :w]


def tta_member_probs(model_fn, x: torch.Tensor, batch: int = 4) -> torch.Tensor:
    """x: (1, 1, H, W) normalised image -> (8, 1, H, W) float32 probabilities, each mapped
    back to the input orientation. model_fn maps (N, 1, h, w) -> logits (N, 1, h, w)."""
    inputs = [forward_transform(x, k, f) for k, f in TTA]
    outs = [None] * len(TTA)
    groups = {}
    for i, t in enumerate(inputs):
        groups.setdefault(tuple(t.shape[-2:]), []).append(i)
    for idx in groups.values():
        for j in range(0, len(idx), batch):
            chunk = idx[j : j + batch]
            logits = padded_logits(model_fn, torch.cat([inputs[i] for i in chunk]))
            probs = torch.sigmoid(logits.float())
            for i, p in zip(chunk, probs):
                outs[i] = inverse_transform(p[None], *TTA[i])
    return torch.cat(outs)


def load_model(final_path, device):
    ck = torch.load(final_path, map_location="cpu", weights_only=False)
    model = build_model(ck["settings"]["encoder"], weights=None)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def expected_files(data, fold: str) -> list[str]:
    spec = resolve_fold(Dataset(data), fold)
    return [f"{roi}__{view}.npy" for roi in spec.predict_rois for view in VIEWS]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/processed", help="standard 1024 crops")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-root", default="runs", help="where <fold>/seed<k>/final.pt is")
    ap.add_argument("--cache-root", default="cache/probs")
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    final_path = run_dir(args.out_root, args.fold, args.seed) / "final.pt"
    if not final_path.exists():
        raise SystemExit(f"no trained model at {final_path}")
    dataset = Dataset(args.data)  # only .regions and .image() are used below
    spec = resolve_fold(dataset, args.fold)
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    model, ck = load_model(final_path, dev)
    if ck["fold"] != args.fold or ck["seed"] != args.seed:
        raise SystemExit(f"{final_path} is fold {ck['fold']} seed {ck['seed']}")
    trained_on = set(ck["config"]["training_rois"])
    if trained_on & set(spec.predict_rois):
        raise SystemExit(f"refusing: model trained on {sorted(trained_on & set(spec.predict_rois))}")
    sha = sha256_file(final_path)
    out = cache_dir(args.cache_root, args.fold, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)  # stale until rewritten at the end

    def model_fn(inp):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
            return model(inp)

    entries = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for region in spec.predict_regions:
            roi = region["roi"]
            for view in VIEWS:
                image = dataset.image(roi, view)
                if list(image.shape) != list(region["crop_yxhw"][-2:]):
                    raise ValueError(f"{roi} {view}: shape {image.shape} != crop {region['crop_yxhw']}")
                x = torch.from_numpy(normalise_whole(image))[None, None].to(dev)
                members = tta_member_probs(model_fn, x, args.tta_batch)[:, 0]  # (8, H, W)
                fused32 = members.mean(0).cpu().numpy()
                fused16 = fused32.astype(np.float16)
                buf = io.BytesIO()
                np.save(buf, fused16, allow_pickle=False)
                atomic_write_bytes(out / f"{roi}__{view}.npy", buf.getvalue())
                stored = fused16.astype(np.float32)  # fractions from exactly what is cached
                entries[f"{roi}__{view}"] = {
                    "roi": roi,
                    "view": view,
                    "shape": list(fused16.shape),
                    "member_fraction_p50": [float((m > 0.5).float().mean()) for m in members],
                    **{f"fraction_p{int(t * 100)}": float((stored > t).mean()) for t in THRESHOLDS},
                }
                print(f"{roi:30s} {view:8s} fraction(p>0.5) {entries[f'{roi}__{view}']['fraction_p50']:.4f}",
                      flush=True)
    meta = {
        "fold": args.fold,
        "seed": args.seed,
        "checkpoint": final_path.as_posix(),
        "checkpoint_sha256": sha,
        "created": now_stamps(),
        "data": str(args.data),
        "data_index_sha256": index_sha256(args.data),
        "predict_rois": spec.predict_rois,
        "training_rois": sorted(trained_on),
        "tta": "members m = 2*k + flip, k = 0..3 quarter turns (torch.rot90 on the last two axes), "
               "flip = left-right flip applied before the rotation; each member's sigmoid map is "
               "mapped back before averaging",
        "normalisation": "z-score over the whole crop being predicted",
        "member_fraction_note": "member_fraction_p50: per TTA member, mean(p > 0.5) of its float32 map",
        "fraction_note": "fraction_p40/50/60: mean(p > t) of the cached float16 fused map",
        "code_sha256": code_sha256(),
        "seconds": round(time.perf_counter() - t0, 1),
        "entries": entries,
    }
    atomic_write_json(out / "meta.json", meta)
    print(f"cached {len(entries)} maps in {out} ({meta['seconds']} s)", flush=True)
    return 0


def cache_complete(data, cache_root, out_root, fold: str, seed: int) -> bool:
    """True if every expected map exists and meta.json matches the current final.pt."""
    import json

    out = cache_dir(cache_root, fold, seed)
    final_path = run_dir(out_root, fold, seed) / "final.pt"
    meta_path = out / "meta.json"
    if not (final_path.exists() and meta_path.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    files = expected_files(data, fold)
    if len(meta.get("entries", {})) != len(files) or not all((out / f).exists() for f in files):
        return False
    return meta.get("checkpoint_sha256") == sha256_file(final_path)


if __name__ == "__main__":
    sys.exit(main())
