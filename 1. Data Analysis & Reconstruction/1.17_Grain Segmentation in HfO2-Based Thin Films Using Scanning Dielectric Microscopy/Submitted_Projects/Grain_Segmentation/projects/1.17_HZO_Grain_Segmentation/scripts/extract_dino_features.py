"""Cache DINOv2 ViT-S/14 patch features (float16, 55x55x384 at 770 px) for real and synthetic inputs. Resumable: existing files are skipped.
Computes features only (no scoring). Output: results/phase5/dino770/<group>/<key>.npy  (git-ignored).
Usage: python scripts/extract_dino_features.py [real|synthetic|all]"""
import json, sys, time, resource
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.label_free import realdata as D, recon_basic as R  # noqa: E402
from src.label_free.dino import Dino  # noqa: E402
from src.evaluation.crossfit import MATERIALS, POSITIONS  # noqa: E402

OUT = ROOT / "results" / "phase5" / "dino770"
SYN = ROOT / "results" / "phase4_synthetic"


def jobs(which):
    if which in ("real", "all"):
        for m in MATERIALS:
            for p in POSITIONS:
                for mod in ("SDM", "PFM"):
                    tag = f"{m}_{p.replace(' ', '')}_{mod}"
                    for d in ("Forward", "Backward"):
                        yield "real", f"{tag}_Z_{d}", (lambda m=m, p=p, mod=mod, d=d: [D.load(m, p, mod, "Z", d)])
                        yield "real", f"{tag}_ZAmpPh_{d}", (lambda m=m, p=p, mod=mod, d=d: [D.load(m, p, mod, "Z", d), D.load(m, p, mod, D.AMP[mod], d), D.load(m, p, mod, D.PHASE[mod], d)])
                    yield "real", f"{tag}_Z_R2", (lambda m=m, p=p, mod=mod: [R.r2_average(D.load(m, p, mod, "Z", "Forward"), D.load(m, p, mod, "Z", "Backward"))[0]])
    if which in ("synthetic", "all"):
        order = ["development", "held_out", "robustness", "scale_20nm", "scale_48nm", "stress_shared_noise_dev", "stress_row_streak_dev"]
        for blk in order:
            man = json.loads((SYN / blk / "manifest.json").read_text())
            for e in man["entries"]:
                f = SYN / blk / e["file"]
                yield f"syn_{blk}", f"{f.stem}_F", (lambda f=f: [np.load(f)["forward"].astype(float)])
        for blk in ["development", "held_out", "robustness"]:
            man = json.loads((SYN / blk / "manifest.json").read_text())
            for e in man["entries"]:
                f = SYN / blk / e["file"]
                yield f"syn_{blk}", f"{f.stem}_R2", (lambda f=f: [R.r2_average(np.load(f)["forward"].astype(float), np.load(f)["backward"].astype(float))[0]])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    net = None; n = 0; t0 = time.time()
    for grp, key, fn in jobs(which):
        out = OUT / grp / f"{key}.npy"
        if out.exists():
            continue
        if net is None:
            net = Dino()
        out.parent.mkdir(parents=True, exist_ok=True)
        feat = net(fn()).astype(np.float16)
        np.save(out.with_suffix(".tmp.npy"), feat); out.with_suffix(".tmp.npy").rename(out)   # atomic: no half-written cache files
        n += 1
        if n % 10 == 0:
            print(f"{n} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB", flush=True)
    print(f"finished {n} new feature maps in {time.time() - t0:.0f} s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB", flush=True)
