"""Validation loss per class, network against "no change" (development diagnostic for s1_train.py)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from copilot.control import bench                                  # noqa: E402
from copilot.control.speed_net import TRAIN_SEED0, make_net        # noqa: E402
import s1_train as t                                               # noqa: E402

rec, ideal, val = t.load(Path(sys.argv[1]), 4)
seed = np.load(next(Path(sys.argv[1]).parent.glob(Path(sys.argv[1]).name + "_*")) / "seed.npy")
st = torch.load(sys.argv[2], weights_only=True)
net = make_net(n_out=st['out.bias'].numel()).cuda().eval()
net.load_state_dict(st)
rng = np.random.default_rng(5)
for i, cls in enumerate(bench.CLASSES):
    scans = np.flatnonzero(val & ((seed - TRAIN_SEED0) // 1000 == i))
    a = b = 0.0
    with torch.no_grad():
        for _ in range(4):
            x, y = t.batch(rec, ideal, scans, rng, 256)
            y = y.cuda()
            a += t.loss_fn(net(x.cuda())[:, :1], y, 10.0).item()
            b += t.loss_fn(torch.zeros_like(y)[:, None], y, 10.0).item()
    print(f"{cls:<9} net {a / 4:.5f}  no change {b / 4:.5f}  ratio {a / b:.3f}")
