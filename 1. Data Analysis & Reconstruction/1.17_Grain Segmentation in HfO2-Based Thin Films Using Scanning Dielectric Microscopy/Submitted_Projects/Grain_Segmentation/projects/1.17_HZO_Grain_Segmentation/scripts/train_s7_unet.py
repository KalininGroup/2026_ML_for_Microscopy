"""S7: synthetic-supervised boundary U-Net. Trained ONLY on generated synthetic images/masks from a separate training seed block
5000-5999 (32 nm cells, random level; disjoint from development 0-19, held-out 1000-1039, robustness 2000-2019, scale 3000-3019).
No real data and no real labels are used. Output: results/phase5/models/s7_unet.pt"""
import sys, json, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.label_free import nets as N  # noqa: E402
from src.synthetic import benchmark as B  # noqa: E402
import os; torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 6)))
out = ROOT / "results" / "phase5" / "models" / "s7_unet.pt"
if out.exists():
    sys.exit("exists")
def sample(rng):
    d = B.generate(int(rng.integers(5000, 6000)), 32, B.LEVELS[int(rng.integers(3))])
    return d["forward"].astype(float), d["boundary"]
net, h = N.train_boundary_unet(sample, iters=int(sys.argv[1]) if len(sys.argv) > 1 else 800, batch=8, patch=96, log=print)
torch.save(net, out); (out.parent / "history_s7.json").write_text(json.dumps(h))
