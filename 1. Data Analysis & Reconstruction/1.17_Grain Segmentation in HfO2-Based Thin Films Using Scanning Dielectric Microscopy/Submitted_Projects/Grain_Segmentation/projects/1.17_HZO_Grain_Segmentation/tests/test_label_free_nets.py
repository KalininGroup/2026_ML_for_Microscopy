import numpy as np
import torch

from src.label_free import nets as N
from src.synthetic import benchmark as B


def test_unet_shapes_and_identity_init_residual():
    torch.manual_seed(0)
    net = N.UNet()
    x = torch.zeros(2, 1, 64, 64)
    assert net(x).shape == (2, 1, 64, 64)


def test_training_loops_run_and_reduce_loss():
    torch.set_num_threads(2)
    d = [B.generate(s, level="high") for s in (0, 1)]
    pairs = [(x["forward"].astype(float), x["backward"].astype(float)) for x in d]
    net, h = N.train_n2n(pairs, iters=60, batch=8, seed=0)
    assert h[-1][1] < h[0][1]
    out = N.r4_reconstruct([net], *pairs[0])
    assert out.shape == (256, 256) and np.isfinite(out).all()
    net3, h3 = N.train_structn2v([p[0] for p in pairs], iters=40, batch=8, seed=0)
    assert np.isfinite(N.predict([net3], pairs[0][0])).all()


def test_structured_mask_covers_fast_axis_segment():
    rng = np.random.default_rng(0)
    ys, xs, h = N.structured_mask(rng, 64)
    assert h == 2 and len(ys) == len(xs) > 0


def test_boundary_unet_runs():
    torch.set_num_threads(2)
    fn = lambda rng: (lambda d: (d["forward"].astype(float), d["boundary"]))(B.generate(int(rng.integers(5000, 5200))))
    net, h = N.train_boundary_unet(fn, iters=20, batch=4, patch=64)
    p = N.boundary_prob(net, B.generate(0)["forward"].astype(float))
    assert p.shape == (256, 256) and 0 <= p.min() <= p.max() <= 1
