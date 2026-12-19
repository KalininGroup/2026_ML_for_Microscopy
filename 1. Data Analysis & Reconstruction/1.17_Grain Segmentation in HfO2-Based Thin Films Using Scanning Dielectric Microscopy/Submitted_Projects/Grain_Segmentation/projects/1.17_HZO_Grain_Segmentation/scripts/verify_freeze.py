"""Create or verify the v0 freeze manifest (file sha256 + environment) and optionally reproduce stored v0 masks.

  python scripts/verify_freeze.py --create configs/label_free/v0_freeze.json   (refuses to overwrite)
  python scripts/verify_freeze.py --check  configs/label_free/v0_freeze.json [--reproduce]
Exit code 1 if any file hash differs or any reproduced mask differs from the stored physical_v1 mask.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

V0_FILES = [
    "src/smartscan_io.py",
    "src/segmentation/physical_runner.py",
    "src/segmentation/multimodal_runner.py",
    "src/segmentation/experiment_runner.py",
    "src/segmentation/threshold_methods.py",
    "src/segmentation/watershed_methods.py",
    "src/segmentation/marker_refinement.py",
    "src/segmentation/marker_pilot.py",
    "src/segmentation/evaluation.py",
    "src/segmentation/boundary_core.py",
    "configs/phase3b_baseline_config.yaml",
    "docs/figures/phase_h_analysis.py",
    "docs/figures/phase_h_data_import.py",
]
CONFIG_ID = "watershed_s1_d9_min16"
REPRO_SAMPLE = [("SDM Z Height", "Forward", "HZO", "Position 2"), ("SDM Z Height", "Backward", "HfO2", "Position 3"),
                ("PFM Z Height", "Forward", "ZrO2", "Position 1"), ("PFM Z Height", "Backward", "HZO", "Position 3")]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def env():
    import numpy, scipy, skimage, tifffile, pandas, yaml
    try:
        import cv2
        cvv = cv2.__version__
    except ImportError:
        cvv = None
    return dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__, scikit_image=skimage.__version__,
                tifffile=tifffile.__version__, pandas=pandas.__version__, opencv=cvv, pyyaml=yaml.__version__)


def reproduce():
    import numpy as np
    import tifffile as tf
    from src.segmentation.experiment_runner import load_config
    from src.segmentation.physical_runner import CHANNELS, find_file, to_uint8
    from src.segmentation.multimodal_runner import run_grid
    from src.smartscan_io import read_smartscan
    data = ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c"
    cfg = load_config(ROOT / "configs/phase3b_baseline_config.yaml")
    bad = []
    for ch, d, m, p in REPRO_SAMPLE:
        mod, tok = CHANNELS[ch]
        img, _ = to_uint8(read_smartscan(find_file(data, m, p, mod, tok, d)).values)
        new = run_grid(img, cfg)[CONFIG_ID]
        old = tf.imread(ROOT / "results/phase_h_runs/physical_v1/masks" / f"{ch.replace(' ', '_')}__{d}" / f"{m}_{p.replace(' ', '_')}_{CONFIG_ID}.tiff")
        same = np.array_equal(new, old)
        print(f"  reproduce {ch} {d} {m} {p}: {'identical' if same else 'DIFFERENT'}")
        if not same:
            bad.append((ch, d, m, p))
    return bad


ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--create", type=Path)
g.add_argument("--check", type=Path)
ap.add_argument("--reproduce", action="store_true")
a = ap.parse_args()
if a.create:
    if a.create.exists():
        sys.exit(f"Refusing to overwrite {a.create}")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    a.create.write_text(json.dumps(dict(version="v0", description="classical watershed (watershed_s1_d9_min16) on physical-value topography, per scan direction",
                                        git_head_at_freeze=head, working_tree_note="uncommitted changes allowed; files below are the frozen content",
                                        stretch="0.5-99.5 percentile to uint8", config_id=CONFIG_ID, files={f: sha(f) for f in V0_FILES},
                                        environment=env()), indent=2) + "\n")
    print("created", a.create)
else:
    m = json.loads(a.check.read_text())
    diff = [f for f, h in m["files"].items() if sha(f) != h]
    print("file hashes:", "all match" if not diff else f"MISMATCH {diff}", f"({len(m['files'])} files)")
    cur = env()
    for k, v in m["environment"].items():
        if cur.get(k) != v:
            print(f"  environment differs: {k} frozen {v} now {cur.get(k)}")
    bad = reproduce() if a.reproduce else []
    sys.exit(1 if diff or bad else 0)
