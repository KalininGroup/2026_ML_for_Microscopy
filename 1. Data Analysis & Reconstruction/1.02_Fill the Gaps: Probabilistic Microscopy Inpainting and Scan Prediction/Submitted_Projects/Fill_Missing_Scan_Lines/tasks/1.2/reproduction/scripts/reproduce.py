#!/usr/bin/env python3
"""End-to-end comparison on one split of the organizer archive, into a fresh output directory.

  .venv/bin/python scripts/reproduce.py --split heldout --out runs/final/heldout_a

Writes  static_<split>.csv   every (image, organizer mask, method): organizer metrics on the missing pixels
        replay_<split>.csv   every (sequence, reconstructor, schedule, budget, frame)
        static_<split>.md / replay_<split>.md   tables
        manifest.json        checksums of every input (archive, kit, model, calibration, policy), versions, split
Nothing is tuned here: the methods, fillgaps/policy.json, models/*.pt and models/calibration.json are read as they are.
The held-out split needs hillclimb/HOLDOUT_UNLOCKED (scripts/freeze.py) and refuses to run if any code,
parameter, weight or calibration file changed since the freeze.
"""
import argparse, hashlib, json, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fillgaps import data, masks, methods, registry, replay_eval as RE, static, hc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["dev", "heldout", "calib", "train"])
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--static-methods", nargs="+", default=["linear", "bridge2d", "structured", "unet"])
ap.add_argument("--recons", nargs="+", default=["linear", "prev", "fusion", "structured", "unet"])
ap.add_argument("--policies", nargs="+", default=["uniform", "uniform_ends", "interleaved", "random", "adaptive", "adaptive_hedged", "oracle", "oracle_lag1"])
ap.add_argument("--fractions", nargs="+", type=float, default=registry.FRACTIONS)
ap.add_argument("--only", choices=["static", "replay"], default=None)
a = ap.parse_args()
if a.split == "heldout":
    from fillgaps import freeze
    freeze.check()                          # frozen, and unchanged since the freeze
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def sha(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


import numpy, scipy, skimage, torch  # noqa: E402
recs = data.images(a.split)
seqs = data.sequences(a.split)
img_digest = hashlib.sha256("".join(sha(data.IMG_DIR / r["name"]) for r in recs).encode()).hexdigest()
manifest = dict(
    split=a.split, images=len(recs), groups=sorted({r["group"] for r in recs}),
    sequences={k: [r["name"] for r in v] for k, v in seqs.items()},
    image_files_sha256=img_digest,
    kit={f: sha(ROOT / "kit" / "starter_kit" / f, "md5") for f in ("scar.py", "evaluate.py")},
    policy=registry.adaptive_params(), policy_sha256=sha(registry.POLICY_JSON),
    policy_hedged=registry.adaptive_params(registry.POLICY_HEDGED_JSON),
    calibration_sha256=sha(methods.CAL_PATH),
    unet_sha256=sha(ROOT / "models" / "unet.pt") if (ROOT / "models" / "unet.pt").exists() else None,
    mask_suite={k: [v[0], v[1]] for k, v in masks.SUITE.items()}, mask_base_seed=0,
    fractions=a.fractions, static_methods=a.static_methods, recons=a.recons, policies=a.policies,
    versions=dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                  skimage=skimage.__version__, torch=torch.__version__),
)
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))

t = time.time()
if a.only != "replay":
    rows = static.run(a.split, list(masks.SUITE), {m: methods.get(m) for m in a.static_methods}, workers=a.workers)
    static.save(rows, str(out / f"static_{a.split}.csv"))
    md = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables.py"), "static", str(out / f"static_{a.split}.csv")],
                        capture_output=True, text=True, check=True).stdout
    (out / f"static_{a.split}.md").write_text(md)
    print(f"static: {len(rows)} cases, {time.time() - t:.0f} s", flush=True)
t = time.time()
if a.only != "static":
    recons = {n: registry.RECONS[n] for n in a.recons}
    pols = {n: registry.policy_factory(n) for n in a.policies}
    skip = {(r, p) for r in a.recons for p in a.policies if p.startswith("oracle") and r != "linear"}
    rows = RE.run(seqs, recons, pols, a.fractions, a.workers, cals=methods.calibrators(), skip=skip)
    RE.save(rows, str(out / f"replay_{a.split}.csv"))
    md = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables.py"), "replay", str(out / f"replay_{a.split}.csv")],
                        capture_output=True, text=True, check=True).stdout
    (out / f"replay_{a.split}.md").write_text(md)
    print(f"replay: {len(rows)} frame scores, {time.time() - t:.0f} s", flush=True)
