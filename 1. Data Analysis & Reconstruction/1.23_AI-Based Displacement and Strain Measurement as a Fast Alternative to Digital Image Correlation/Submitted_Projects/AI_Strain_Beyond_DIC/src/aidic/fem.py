"""Physically-based displacement fields from a small 2-D finite-element model (scikit-fem).

Plane-stress linear elasticity on a structured P1 triangle mesh covering the image, with
heterogeneous stiffness:
  grains  : Voronoi grains with log-normal Young's modulus (contrast up to ~5x)
  hole    : soft circular inclusion (E -> 1e-3 E0), i.e. a pore
  notch   : thin slit of near-zero stiffness from an edge (crack-like, very steep gradients)
  soften  : grains + iterative secant softening E <- E0 / (1 + (eps_eq/eps_c)^4), which
            concentrates strain into bands (a cheap stand-in for plastic localisation)
Uniaxial tension by prescribed displacement of two opposite edges.  The nodal field is used
as an exactly known displacement u(X) (bilinear between nodes) to render image pairs.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP1, ElementVector, MeshTri, condense, solve
from skfem.helpers import ddot, sym_grad, trace

from .synth import Field

FEM_KINDS = ["grains", "hole", "notch", "soften"]


@BilinearForm
def _elastic(u, v, w):
    eu, ev = sym_grad(u), sym_grad(v)
    return 2 * w["mu"] * ddot(eu, ev) + w["lam"] * trace(eu) * trace(ev)


def solve_fem(h, w, kind, rng: np.random.Generator, n_el=56):
    xs = np.linspace(0, w - 1, n_el + 1)
    ys = np.linspace(0, h - 1, n_el + 1)
    m = MeshTri.init_tensor(xs, ys)
    ib = Basis(m, ElementVector(ElementTriP1()))
    b0 = ib.with_element(ElementTriP0())
    cx, cy = m.p[:, m.t].mean(1)
    nel = m.t.shape[1]
    # grains
    ng = int(rng.integers(6, 30))
    seeds = rng.uniform([0, 0], [w, h], (ng, 2))
    gid = np.argmin((cx[:, None] - seeds[None, :, 0]) ** 2 + (cy[:, None] - seeds[None, :, 1]) ** 2, 1)
    Eg = np.exp(rng.normal(0, 0.45, ng))
    E = Eg[gid] if kind in ("grains", "soften") else np.exp(rng.normal(0, 0.1, ng))[gid]
    if kind == "hole":
        r = rng.uniform(0.08, 0.2) * min(h, w)
        c = rng.uniform(0.3, 0.7, 2) * [w, h]
        E = np.where((cx - c[0]) ** 2 + (cy - c[1]) ** 2 < r * r, 1e-3, E)
    if kind == "notch":
        L = rng.uniform(0.25, 0.55) * w
        y0 = rng.uniform(0.35, 0.65) * h
        half = 0.6 * (h / n_el)
        from_left = rng.random() < 0.5
        inside = (np.abs(cy - y0) < half) & ((cx < L) if from_left else (cx > w - L))
        E = np.where(inside, 1e-4, E)
    nu = 0.3
    load_y = rng.random() < 0.7
    eps_target = rng.uniform(0.003, 0.025)

    def assemble_solve(Eel):
        mu = Eel / (2 * (1 + nu))
        lam = Eel * nu / (1 - nu ** 2)  # plane stress
        K = _elastic.assemble(ib, mu=b0.interpolate(mu), lam=b0.interpolate(lam))
        x = np.zeros(K.shape[0])
        if load_y:
            lo = m.nodes_satisfying(lambda P: P[1] < 1e-6)
            hi = m.nodes_satisfying(lambda P: P[1] > h - 1 - 1e-6)
            comp = 1
            L = h - 1
        else:
            lo = m.nodes_satisfying(lambda P: P[0] < 1e-6)
            hi = m.nodes_satisfying(lambda P: P[0] > w - 1 - 1e-6)
            comp = 0
            L = w - 1
        d_lo = ib.nodal_dofs[comp, lo]
        d_hi = ib.nodal_dofs[comp, hi]
        pin = ib.nodal_dofs[1 - comp, lo[:1]]
        x[d_hi] = eps_target * L
        D = np.concatenate([d_lo, d_hi, pin])
        return solve(*condense(K, np.zeros(K.shape[0]), x=x, D=D))

    sol = assemble_solve(E)
    if kind == "soften":
        E0 = E.copy()
        for _ in range(5):
            gu = ib.interpolate(sol).grad  # (2,2,nel,nqp)
            exx, eyy = gu[0, 0].mean(1), gu[1, 1].mean(1)
            exy = 0.5 * (gu[0, 1] + gu[1, 0]).mean(1)
            eq = np.sqrt(exx ** 2 + eyy ** 2 - exx * eyy + 3 * exy ** 2)
            ec = np.quantile(eq, 0.85)
            E = E0 / (1 + (eq / ec) ** 4)
            sol = assemble_solve(E)
    U = sol[ib.nodal_dofs[0]]
    V = sol[ib.nodal_dofs[1]]
    # nodal values -> (ny, nx) grid
    ix = np.round(m.p[0] / (w - 1) * n_el).astype(int)
    iy = np.round(m.p[1] / (h - 1) * n_el).astype(int)
    Ug = np.zeros((n_el + 1, n_el + 1))
    Vg = np.zeros_like(Ug)
    Ug[iy, ix] = U
    Vg[iy, ix] = V
    # remove mean, add a random rigid motion
    Ug -= Ug.mean()
    Vg -= Vg.mean()
    th = math.radians(rng.uniform(-0.3, 0.3))
    t = rng.uniform(-2, 2, 2)
    gx, gy = np.meshgrid(xs - w / 2, ys - h / 2)
    Ug += t[0] + (math.cos(th) - 1) * gx - math.sin(th) * gy
    Vg += t[1] + math.sin(th) * gx + (math.cos(th) - 1) * gy
    return Ug.astype(np.float32), Vg.astype(np.float32)


def fem_field(h, w, kind, rng, device="cuda") -> Field:
    Ug, Vg = solve_fem(h, w, kind, rng)
    G = torch.as_tensor(np.stack([Ug, Vg]), device=device)[None]

    def f(X, Y):
        shp = X.shape
        gx = (2 * X / (w - 1) - 1).reshape(1, -1, 1)
        gy = (2 * Y / (h - 1) - 1).reshape(1, -1, 1)
        s = F.grid_sample(G, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)
        return s[0, 0].reshape(shp), s[0, 1].reshape(shp)

    return Field("fem_" + kind, [f], None)
