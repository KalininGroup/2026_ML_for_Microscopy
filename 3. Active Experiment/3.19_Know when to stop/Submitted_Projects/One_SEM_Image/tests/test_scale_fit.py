"""Paired exposure and activation recomputation must not change the learning problem."""

from __future__ import annotations

from contextlib import nullcontext

import fit
import numpy as np
import pytest
import torch
from common import read_json
from network import Measurement
from scale_fit import cells, recompute
from strict_quadrants import strict_area


def test_recompute_actual_aloe() -> None:
    """Check all logits, gradients and persistent buffers, including running RMS updates."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        net = Measurement("aloe").train()
        x = torch.rand(8, 1, 32, 32)
        y = torch.rand(2, 32, 32).repeat_interleave(4, dim=0)
        groups = torch.arange(2).repeat_interleave(4)
        scores = []
        prior = {k: v.clone() for k, v in net.named_buffers()}
        for context in (nullcontext(), recompute(net)):
            for name, buf in net.named_buffers():
                buf.copy_(prior[name])
            net.zero_grad(set_to_none=True)
            with context:
                out = net(x)
                strict_area(out, y, groups).backward()
            values = [out.detach(), *[b.clone() for b in net.buffers()]]
            values.extend(t.grad.clone() for t in net.parameters() if t.grad is not None)
            scores.append(values)
            counters = [
                int(a) for k, a in net.named_buffers() if k.endswith("num_batches_tracked")
            ]
            assert counters == [1] * 8
        assert all(torch.equal(a, b) for a, b in zip(*scores, strict=True))
        assert not any("forward" in m.__dict__ for m in net.modules())


@pytest.mark.parametrize("fold", ["01", "12", "02", "0", "1", "2"])
def test_schedule_draws(fold: str) -> None:
    """Check equal image and field participation in each outer and inner fit."""
    order = np.repeat(np.arange(len(fold) * 4), 4)
    for seed in read_json(fit.CONFIG)["inputs"]["seed_list"]:
        draws = fit.schedule(order.tolist(), 384, 2, 4, seed)
        assert np.all(order[draws[:, :, 2:]] == draws[:, :, :1])
        assert np.all(np.bincount(draws[:, :, 2:].ravel()) == 192 // len(fold))


def test_side_matching() -> None:
    """No unpaired outer fit or dispensable singleton can enter the design."""
    assert len(cells()) == 36
    for fold in ("01", "02", "12", "0", "1", "2"):
        for seed in read_json(fit.CONFIG)["inputs"]["seed_list"]:
            assert {s for s, g, i in cells() if (g, i) == (fold, seed)} == (
                {256, 512, 128} if len(fold) == 2 else {256}
            )
