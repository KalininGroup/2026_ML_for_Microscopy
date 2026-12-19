"""Exact-model refinement: least squares on Ronchigram intensities with the replica forward model (torch)."""
import numpy as np, torch
import ronch_torch as rt

def refine(p0, imgs, knobs, iters=30, blur=None):
    """p0: initial mis estimate (p units). imgs: list of (256,256) measured; knobs: list of knob p-vectors."""
    meas = torch.tensor(np.array([im[rt.rm.INSIDE] for im in imgs]), dtype=torch.float64)
    K = torch.tensor(np.array(knobs))
    sc = torch.tensor([1, 1, 1, 10, 10, 10, 10, 1, 1, 1.0])  # optimise in roughly balanced units
    z = torch.tensor(p0 / sc.numpy(), requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=1, max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        r = rt.ronch(z * sc + K)
        loss = ((r - meas) ** 2).mean()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        loss = ((rt.ronch(z * sc + K) - meas) ** 2).mean().item()
    return (z * sc).detach().numpy(), loss
