"""Our colleague's simulated curves (eight contact laws, quasi-static), written again for PyTorch so that they can be drawn on the GPU during the training. The recipe and all its ranges are his
(branch add-c1-15-contact-point-detection, contact_point_detection.py, simulate()); added here is only the second label, the minimum of the noise-free curve after touch. Forces in nN of an unknown scale."""
import math, torch
FAMILIES = ["linear", "hertz", "cone", "powerlaw", "series", "dmt", "snapin", "viscous"]; L, P0 = 320, 612


def smooth6(v):
    return torch.nn.functional.avg_pool1d(torch.nn.functional.pad(v[:, None], (3, 2), mode='reflect'), 6, 1)[:, 0]


def simulate(n, g, families=None, p_none=.06):
    dv = g.device; U = lambda a, b: a + (b - a) * torch.rand(n, 1, generator=g, device=dv); LU = lambda a, b: torch.exp(U(math.log(a), math.log(b))); Z = lambda s: s * torch.randn(n, 1, generator=g, device=dv); w = torch.where; B = lambda p: torch.rand(n, 1, generator=g, device=dv) < p
    ids = torch.tensor([FAMILIES.index(f) for f in (families or FAMILIES)], device=dv); fam = ids[torch.randint(0, len(ids), (n,), generator=g, device=dv)][:, None]; is_ = lambda *k: torch.isin(fam, torch.tensor([FAMILIES.index(q) for q in k], device=dv))
    t = torch.arange(L, device=dv, dtype=torch.float32)[None]; A = U(50, 250); jit = U(-6, 6); hh = lambda q: A * (1 + torch.cos(2 * math.pi * (q + jit) / P0)); h = hh(t); tc = U(60, 305); none = B(p_none); tc = w(none, 1e9, tc); hc = w(none, -1., hh(tc)); u = (hc - h).clamp(min=0); k = LU(.08, 3)
    m = w(is_('linear'), 1., w(is_('hertz'), 1.5, w(is_('cone'), 2., U(1, 2.3)))); rho = w(is_('linear'), LU(.01, .1), w(is_('series'), LU(.5, 30), LU(.02, 20)))
    um = u.amax(1, keepdim=True).clamp(min=1e-6); Fr = .5 * k * um / (1 + rho); c = Fr / (rho * Fr / k).clamp(min=1e-9) ** m; lo, hi = torch.zeros_like(u), k * u
    for _ in range(30): mid = .5 * (lo + hi); s = mid / k + (mid / c) ** (1 / m) < u; lo, hi = w(s, mid, lo), w(s, hi, mid)
    F = .5 * (lo + hi); con = u > 0; S = .3 * k * A; adh = is_('dmt', 'snapin') | B(.35); Fad = w(adh, U(.01, .4), 0.) * S; F = F - Fad * w(con, 1., (1 + (h - hc).clamp(min=0) / U(.3, 3)) ** -2.)
    snap = is_('snapin') | (adh & B(.4)); amp = w(snap, U(.2, 1), U(0, .15)) * (Fad + .03 * S); dt = t - tc; d0 = dt.clamp(min=0); F = F + w(dt >= 0, -amp * torch.exp(-d0 / U(5, 40)) * torch.cos(2 * math.pi * d0 / U(8, 30)), 0.)
    visc = is_('viscous') | B(.1); du = torch.gradient(u, dim=1)[0]; F = F + w(visc, U(.1, .5), 0.) * F.amax(1, keepdim=True) / du.amax(1, keepdim=True).clamp(min=1e-9) * du * con
    gate = torch.sigmoid(-((t - tc) / U(1, 6)).clamp(-50, 50)); F = F + U(0, 1) ** 1.5 * U(.02, .3) * S * torch.exp(-t / U(80, 900)) * torch.sin(2 * math.pi * t / U(28, 50) + U(0, 6.2832)) * gate + U(0, .01) * S * torch.sin(2 * math.pi * t / U(5, 12) + U(0, 6.3)) * gate
    ft = w(none, -1., tc)[:, 0]; sm = w((t >= tc) & (t <= 306), F, torch.inf).argmin(1).float(); sm = w(none[:, 0], -1., torch.maximum(sm, ft))
    ph = 2 * math.pi * t / P0; F = F + S * (Z(.02) + Z(.015) * torch.cos(ph) + Z(.015) * torch.sin(ph) + Z(.005) * torch.cos(2 * ph)); sg = LU(.001, .05) * S; F = F + sg * torch.randn((n, L), generator=g, device=dv)
    F = (F + U(0, 1.2) * sg * smooth6(torch.randn((n, L), generator=g, device=dv)) * 6 ** .5) * LU(.3, 3); return dict(x=F, ft=ft, sm=sm, A=A[:, 0], fam=fam[:, 0])
