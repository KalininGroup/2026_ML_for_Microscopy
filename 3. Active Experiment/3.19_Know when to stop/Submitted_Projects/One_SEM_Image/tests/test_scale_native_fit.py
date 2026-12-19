"""Full-resolution recomputation must retain the paired training objective."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from network import Measurement
from scale_fit import SC
from scale_native_fit import cells, recompute
from strict_quadrants import strict_area


def test_matched_design() -> None:
    """Every original outer assignment gets one repeat and one native-resolution fit."""
    assert len(cells()) == 18
    assert set(cells()) == {
        (side, fold, seed) for side in (512, 1024) for fold in SC["folds"] for seed in SC["seeds"]
    }


def test_full_batch_recomputation() -> None:
    """Compare every parameter gradient and running statistic on an eight-image batch."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        net = Measurement("aloe").double().train()
        x = torch.rand(8, 1, 32, 32, dtype=torch.float64)
        y = torch.rand(2, 32, 32, dtype=torch.float64).repeat_interleave(4, dim=0)
        groups = torch.arange(2).repeat_interleave(4)
        original = {name: buf.clone() for name, buf in net.named_buffers()}
        results = []
        for context in (nullcontext(), recompute(net)):
            for name, buf in net.named_buffers():
                buf.copy_(original[name])
            net.zero_grad(set_to_none=True)
            with context:
                out = net(x)
                strict_area(out, y, groups).backward()
            values = [out.detach(), *(buf.clone() for buf in net.buffers())]
            values.extend(t.grad.clone() for t in net.parameters() if t.grad is not None)
            results.append(values)
            counters = [
                int(buf) for k, buf in net.named_buffers() if k.endswith("num_batches_tracked")
            ]
            assert counters == [1] * 8
        for expected, actual in zip(*results, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
        assert not any("forward" in layer.__dict__ for layer in net.modules())
