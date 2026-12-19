"""Pack a trained run into a weights bundle for a GitHub Release (T13, R16).

Run it on the hub, where the weights are, from the repo root:

    python scripts/package_weights.py --run ~/results-split-v2/runs/<run_id> --name b0-split-v2-seed0

Writes <name>.zip into the current folder, containing <name>/:

    weights.pt          the model (state dict)
    config.json         the settings it was trained with
    scores_val.json     its validation scores
    train_meta.json     epochs, GPU seconds, library versions
    MODEL.md            what it is, how it was made, how to use it
    SHA256SUMS          checksums of the files above

job.json is left out on purpose: it holds absolute hub paths. What matters from
it (track, seed, split file, budget) is copied into MODEL.md.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import zipfile

KEEP = ["weights.pt", "config.json", "scores_val.json", "train_meta.json"]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def model_card(name, run_id, job, cfg, scores, meta):
    s = {k: scores.get(k) for k in ("iou_martensite", "iou_ferrite", "miou", "frac_mae_pp", "frac_err_pp", "n_images")}
    settings = "\n".join(f"| `{k}` | `{v}` |" for k, v in cfg.items())
    return f"""# {name}

Ferrite / martensite segmentation of SEM images of DP800 dual-phase steel, trained for
challenge 1.21 of Microscopy Hackathon 3.

## Provenance

| | |
|---|---|
| run | `{run_id}` |
| track | {job.get("track", "?")} |
| seed | {job.get("seed", "?")} |
| split | `{os.path.basename(job.get("split_path", "?"))}` (in the repo under `data/splits/`) |
| training | {meta.get("epochs", "?")} epochs, {meta.get("gpu_seconds") or meta.get("train_seconds", 0):.0f} s on {meta.get("device", "?")} |
| code | commit `{git_commit()}` |
| data | Zenodo 11224127 (CC BY 4.0), fields 0-170 of `1_GAN/Data.zip` |

## Settings

| setting | value |
|---|---|
{settings}

Input: one grayscale channel, normalised as `(x / 255 - 0.449) / 0.226`. Output: 2 classes,
0 ferrite, 1 martensite.

## Validation scores ({s["n_images"]} images)

| | |
|---|---|
| martensite IoU | {s["iou_martensite"]:.4f} |
| ferrite IoU | {s["iou_ferrite"]:.4f} |
| mean IoU | {s["miou"]:.4f} |
| martensite fraction error, mean abs | {s["frac_mae_pp"]:.2f} pp |
| martensite fraction error, signed | {s["frac_err_pp"]:+.2f} pp |

## Use

```bash
python scripts/predict.py --model {name}/ image.png
```

or in Python, from the repo root with `src` on the path:

```python
from mh3.predict import load_model, predict, phase_fractions
model, cfg = load_model("{name}")
labels = predict(model, cfg, "image.png")
print(phase_fractions(labels))
```
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="a run folder with weights.pt")
    ap.add_argument("--name", required=True, help="bundle name, e.g. b0-split-v2-seed0")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    run = os.path.expanduser(args.run)
    missing = [f for f in KEEP + ["job.json"] if not os.path.exists(os.path.join(run, f))]
    if missing:
        raise SystemExit(f"{run} is missing {missing}")
    load = lambda f: json.load(open(os.path.join(run, f)))  # noqa: E731
    job, cfg, scores, meta = load("job.json"), load("config.json"), load("scores_val.json"), load("train_meta.json")

    folder = os.path.join(args.out, args.name)
    os.makedirs(folder, exist_ok=True)
    for f in KEEP:
        shutil.copy2(os.path.join(run, f), os.path.join(folder, f))
    with open(os.path.join(folder, "MODEL.md"), "w") as fh:
        fh.write(model_card(args.name, os.path.basename(os.path.normpath(run)), job, cfg, scores, meta))
    files = KEEP + ["MODEL.md"]
    with open(os.path.join(folder, "SHA256SUMS"), "w") as fh:
        for f in files:
            fh.write(f"{sha256(os.path.join(folder, f))}  {f}\n")

    zpath = os.path.join(args.out, args.name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + ["SHA256SUMS"]:
            z.write(os.path.join(folder, f), os.path.join(args.name, f))
    print(f"wrote {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB): {', '.join(files + ['SHA256SUMS'])}")


if __name__ == "__main__":
    main()
