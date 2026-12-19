"""The challenge score, rewritten from TEM-view's js/scenarios.js."""
import math
import torch
from ronch_sim import basis

_r = torch.arange(1, 25)[:, None] / 24 * .030
_a = torch.arange(72)[None] / 72 * 2 * math.pi
_B = basis((_r * _a.cos()).flatten(), (_r * _a.sin()).flatten())


def phase_error(p):
    """Largest residual phase inside 30 mrad, in units of pi/4, for aberrations p (1 x 10)."""
    return (p.detach().cpu().float().view(1, 10) @ _B).abs().max().item() / (math.pi / 4)


def score(e):
    return round(100 if e <= 1 else 100 * math.exp(-((e - 1) / 3) ** 2))
