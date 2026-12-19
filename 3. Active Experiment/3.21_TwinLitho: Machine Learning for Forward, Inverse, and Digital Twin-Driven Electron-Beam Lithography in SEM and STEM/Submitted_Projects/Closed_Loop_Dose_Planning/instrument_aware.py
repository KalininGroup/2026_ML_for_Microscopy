"""Instrument-aware dose refinement: plan the dose THROUGH the beam's dwell-time quantisation (straight-through estimator)."""
import numpy as np, torch
from twin_torch import fidelity_loss, NOMINAL
CAP = NOMINAL.cap
from digital_twin import Instrument, unit_dwell_us


def quantize_ste(dose, inst: Instrument):
    f = unit_dwell_us(inst)
    k = torch.round(dose * f / inst.tick_us)
    k_hi = min(int(np.floor(inst.max_us / inst.tick_us + 1e-10)), int(np.floor(CAP * f / inst.tick_us + 1e-10)))
    k_lo = max(1, int(np.ceil(inst.min_us / inst.tick_us - 1e-10)))
    k = torch.clamp(k, max=k_hi); k = torch.where(k < k_lo, torch.zeros_like(k), k)
    q = k * inst.tick_us / f
    return dose + (q - dose).detach()                       # forward: quantised, backward: identity


def instrument_refine(dose0, target, twin, inst, steps=30, lr=0.05):
    dose = dose0.clone().requires_grad_(); opt = torch.optim.Adam([dose], lr=lr)
    best, best_loss = dose0.clone(), float('inf')
    for _ in range(steps):
        q = quantize_ste(dose, inst)
        loss = fidelity_loss(twin.forward(q), target, q, CAP).sum()
        if loss.item() < best_loss: best_loss, best = loss.item(), dose.detach().clone()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dose.clamp_(0, CAP)
    return best
