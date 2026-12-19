"""Track T: the transformer tip estimator (model, differentiable tip renderer, packing of tip targets).

    conda run -n microhack python -m copilot.learned.tipnet        # self-check

Tip description (contract v1, `copilot.contracts.TipParams`): a cone apex (radius, half-angle, plateau) plus
lobes; a lobe is a second apex (kind "apex", same profile as the main apex) or an elliptic paraboloid (debris).
`pack_tip` turns a TipParams into a fixed-length float vector (PACK_LEN) so targets can be batched;
`render_packed` renders a batch of such vectors in torch exactly like `contracts.render_tip` (checked below).

Model (`TipNet`): input a window of the newest CONTEXT lines (trace, retrace, their difference), WIDTH columns,
heights in nm with each row's median removed, shown at unit spread (the spread and the pixel size enter every
token). Convolution stem to tokens, transformer encoder, then mean and max pooling over all tokens and over the
tokens of the newest stripe, an MLP trunk and linear heads (learned query tokens were tried first: on 64 fixed
windows they did not learn the apex radius in 300 steps). The answer is the tip of the newest line.
Lobe slots are rendered and combined by a maximum, so the loss on the rendered kernel needs no slot matching.
Outputs: main apex parameters, per-slot lobe parameters with a presence weight, class logits (Auburn's five
classes, the state of the newest line), and `log_err`, the network's estimate of its own kernel error
(confidence). "Stripe is valid" has no head yet: there is no invalid data in training (T1 scope).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from copilot.contracts import Lobe, TipParams

CONTEXT = 128            # lines of context ending at the newest line (critique: >= 2x kernel half-width at 1 nm/px)
WIDTH = 512              # columns per window
STRIPE = 16              # the newest stripe: the lines the answer is about
KERNEL_HALF = (40, 72)   # (hy, hx) px of the rendered kernel: debris reaches |dv| <= 30 nm, du <= 63 nm (+ lobe)
MAX_LOBES = 6            # lobes in a target (largest debris catalog entry has 5)
SLOTS = 6                # lobe slots the model predicts
HEIGHT_SCALE = 20.0      # nm; network input is height / HEIGHT_SCALE
ABSENT_DEPTH = 300.0     # nm pushed below the apex for an absent lobe

_MAIN = 4                # radius, half-angle, plateau, number of lobes
_LOBE = 8                # fields of one packed lobe, listed on the next line
# lobe fields: present, du, dv, recess, radius_a, radius_b, angle_deg, is_apex  (angle stored in degrees)
PACK_LEN = _MAIN + MAX_LOBES * _LOBE


# ----------------------------------------------------------------------------------------------------------
# packing of targets
# ----------------------------------------------------------------------------------------------------------
def pack_tip(tip: TipParams) -> np.ndarray:
    """TipParams -> float64 vector of PACK_LEN (cone profile only: every Auburn tip is a cone)."""
    if tip.profile != "cone":
        raise ValueError("only the cone profile is packed")
    if len(tip.lobes) > MAX_LOBES:
        raise ValueError(f"at most {MAX_LOBES} lobes")
    out = np.zeros(PACK_LEN)
    out[:_MAIN] = tip.radius_nm, tip.half_angle_deg, tip.plateau_radius_nm, len(tip.lobes)
    for k, lobe in enumerate(tip.lobes):
        out[_MAIN + k * _LOBE: _MAIN + (k + 1) * _LOBE] = (
            1.0, lobe.du_nm, lobe.dv_nm, lobe.recess_nm, lobe.radius_a_nm, lobe.radius_b_nm, lobe.angle_deg,
            1.0 if lobe.kind == "apex" else 0.0)
    return out


def unpack_tip(vec) -> TipParams:
    """Inverse of `pack_tip`."""
    v = np.asarray(vec, np.float64)
    lobes = []
    for k in range(MAX_LOBES):
        p, du, dv, rec, ra, rb, ang, apex = v[_MAIN + k * _LOBE: _MAIN + (k + 1) * _LOBE]
        if p > 0.5:
            lobes.append(Lobe(du, dv, rec, ra, rb, ang, kind="apex" if apex > 0.5 else "paraboloid"))
    return TipParams(v[0], v[1], v[2], "cone", tuple(lobes))


def packed_to_render(p: torch.Tensor):
    """Packed targets (B, PACK_LEN) -> (main (B, 3), lobes (B, MAX_LOBES, 9)) in the renderer's format."""
    main = p[:, :3]
    lob = p[:, _MAIN:].reshape(-1, MAX_LOBES, _LOBE)
    ang = torch.deg2rad(lob[..., 6])
    present = lob[..., 0] > 0.5
    ra, rb = (torch.where(present, lob[..., i], torch.ones_like(lob[..., i])) for i in (4, 5))  # absent: no 1/0
    lobes = torch.stack([lob[..., 0], lob[..., 1], lob[..., 2], lob[..., 3], ra, rb,
                         torch.cos(2 * ang), torch.sin(2 * ang), lob[..., 7]], dim=-1)
    return main, lobes


# ----------------------------------------------------------------------------------------------------------
# renderer
# ----------------------------------------------------------------------------------------------------------
def _cone_depth(r, radius, half_angle):
    """Height of a cone apex with a tangent spherical cap above its top at distance r (torch, broadcasting)."""
    tangent = radius * torch.cos(half_angle)
    rr = torch.minimum(r, tangent)
    cap = radius - torch.sqrt(torch.clamp(radius * radius - rr * rr, min=1e-12))
    return cap + F.relu(r - tangent) / torch.tan(half_angle)


def render(main: torch.Tensor, lobes: torch.Tensor, pixel_nm: torch.Tensor, half=KERNEL_HALF,
           tau: float = 0.0) -> torch.Tensor:
    """Kernels (B, 2hy+1, 2hx+1) <= 0 (nm) of a batch of tips.

    main (B, 3): radius_nm, half_angle_deg, plateau_radius_nm (cone profile).
    lobes (B, K, 9): presence in [0, 1], du, dv, recess, radius_a, radius_b, cos 2a, sin 2a, apex weight in [0, 1]
        (1 = second apex, 0 = paraboloid; in between blends the two shapes). Presence < 1 pushes a lobe down by
        (1 - presence) * ABSENT_DEPTH.
    pixel_nm (B,): pixel pitch per sample. tau > 0 replaces the maximum over apex and lobes by a smooth maximum
        tau * logsumexp(./tau) (training: every slot gets a gradient); tau = 0 is the exact maximum.
    """
    hy, hx = half
    dev, dt = main.device, main.dtype
    px = pixel_nm.to(dt).view(-1, 1, 1)
    u = torch.arange(-hx, hx + 1, device=dev, dtype=dt).view(1, 1, -1) * px
    v = torch.arange(-hy, hy + 1, device=dev, dtype=dt).view(1, -1, 1) * px
    radius, angle, plateau = (main[:, i].view(-1, 1, 1) for i in range(3))
    angle = torch.deg2rad(angle)
    r = torch.sqrt(u * u + v * v + 1e-12)
    plateau_depth = _cone_depth(plateau, radius, angle)
    parts = [-F.relu(_cone_depth(r, radius, angle) - plateau_depth)]
    for k in range(lobes.shape[1]):
        pres, du, dv, rec, ra, rb, c2, s2, apex = (lobes[:, k, i].view(-1, 1, 1) for i in range(9))
        x, y = u - du, v - dv
        apex_shape = _cone_depth(torch.sqrt(x * x + y * y + 1e-12), ra, angle)
        sq, dif, cross = x * x + y * y, x * x - y * y, 2 * x * y
        along2 = 0.5 * (sq + dif * c2 + cross * s2)
        across2 = 0.5 * (sq - dif * c2 - cross * s2)
        para_shape = along2 / (2 * ra) + across2 / (2 * rb)
        shape = apex * apex_shape + (1 - apex) * para_shape
        parts.append(-rec - shape - (1 - pres) * ABSENT_DEPTH)
    stack = torch.stack(parts, 0)
    if tau > 0:
        return tau * torch.logsumexp(stack / tau, dim=0)
    return stack.max(dim=0).values


def kernel_l1(pred: torch.Tensor, target: torch.Tensor, relief: torch.Tensor) -> torch.Tensor:
    """Per-sample mean |pred - target| (nm) with both kernels clipped at -relief (the depth the scene can reach),
    averaged over the pixels where the target reaches above -relief."""
    floor = -relief.view(-1, 1, 1).to(pred.dtype)
    a, b = torch.maximum(pred, floor), torch.maximum(target, floor)
    count = (target > floor).flatten(1).sum(1).clamp(min=1)
    return (a - b).abs().flatten(1).sum(1) / count


def union_l1(pred: torch.Tensor, target: torch.Tensor, relief: torch.Tensor) -> torch.Tensor:
    """Per-sample mean |pred - target| (nm), both clipped at -relief, averaged over the pixels where EITHER kernel
    reaches above -relief. Bounded by the relief, so a too-broad estimate costs at most what a too-narrow one does
    (`kernel_l1` divides by the true tip's pixels only and explodes for broad estimates)."""
    floor = -relief.view(-1, 1, 1).to(pred.dtype)
    a, b = torch.maximum(pred, floor), torch.maximum(target, floor)
    count = ((a > floor) | (b > floor)).flatten(1).sum(1).clamp(min=1)
    return (a - b).abs().flatten(1).sum(1) / count


def lobe_loss(out: dict, tip: torch.Tensor, relief: torch.Tensor) -> torch.Tensor:
    """Per-sample loss on the lobe slots directly (the kernel loss gives no gradient to a slot that sits below
    the reachable depth). Each true lobe that can touch the surface (recess < relief) pulls its nearest slot
    (distance in du, dv, recess, nm / 10, 10, 1) and switches it on; slots no true lobe chose are switched off.
    Greedy nearest-slot assignment, no global matching; two lobes may pick the same slot."""
    lob = tip[:, _MAIN:].reshape(-1, MAX_LOBES, _LOBE)
    real = (lob[..., 0] > 0.5) & (lob[..., 3] < relief.view(-1, 1))                   # (B, L)
    pred = out["lobes"]                                                                  # (B, S, 9)
    d = ((lob[:, :, None, 1] - pred[:, None, :, 1]).abs() / 10 + (lob[:, :, None, 2] - pred[:, None, :, 2]).abs() / 10
         + (lob[:, :, None, 3] - pred[:, None, :, 3]).abs())                            # (B, L, S)
    near = d.argmin(2)                                                                   # (B, L)
    pull = (d.gather(2, near[..., None])[..., 0] * real).sum(1)
    want = torch.zeros_like(out["presence_logit"])
    for k in range(MAX_LOBES):
        want = torch.maximum(want, F.one_hot(near[:, k], pred.shape[1]).to(want.dtype) * real[:, k, None])
    on = F.binary_cross_entropy_with_logits(out["presence_logit"], want, reduction="none").sum(1)
    return pull + on


# ----------------------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------------------
class TipNet(nn.Module):
    def __init__(self, dim: int = 192, depth: int = 6, heads: int = 6, slots: int = SLOTS):
        super().__init__()
        self.slots = slots
        c = dim // 4
        self.stem = nn.Sequential(          # (3, 128, 512) -> (dim, 32, 32): 4 lines x 16 columns per token
            nn.Conv2d(3, c, 3, stride=(1, 2), padding=1), nn.GroupNorm(8, c), nn.GELU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 2 * c), nn.GELU(),
            nn.Conv2d(2 * c, dim, 3, stride=2, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, stride=(1, 2), padding=1))
        ty, tx = CONTEXT // 4, WIDTH // 16
        self.pos_y = nn.Parameter(torch.zeros(1, ty, 1, dim))
        self.pos_x = nn.Parameter(torch.zeros(1, 1, tx, dim))
        self.pitch = nn.Linear(2, dim)           # log pixel size, log height scale of the window
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.newest_rows = STRIPE // 4          # token rows that hold the newest stripe
        self.trunk = nn.Sequential(nn.Linear(4 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, 2 * dim), nn.GELU())
        self.head_main = nn.Linear(2 * dim, 4)          # radius, half-angle, plateau, log_err
        self.head_lobe = nn.Linear(2 * dim, 9 * slots)  # per slot: presence, du, dv, recess, ra, rb, c2, s2, apex
        self.head_cls = nn.Linear(2 * dim, 5)
        nn.init.trunc_normal_(self.pos_y, std=0.02)
        nn.init.trunc_normal_(self.pos_x, std=0.02)
        with torch.no_grad():
            self.head_lobe.bias.view(slots, 9)[:, 0] = -1.0   # slots start mostly absent (presence trained directly)
            self.head_lobe.bias.view(slots, 9)[:, 1] = torch.linspace(-8, 8, slots)  # slots start spread in du
            self.head_main.bias[0] = -3.0                      # radius starts small

    def forward(self, x: torch.Tensor, pixel_nm: torch.Tensor) -> dict:
        """x (B, 2, CONTEXT, WIDTH): trace and retrace in nm, row medians removed. pixel_nm (B,).
        The window is divided by its own spread; log pixel size and log spread enter every token."""
        scale = x.flatten(1).std(1).view(-1, 1, 1, 1) + 0.3       # nm; each window is shown at unit spread
        x = torch.cat([x, x[:, :1] - x[:, 1:2]], 1) / scale
        t = self.stem(x.clamp(-20, 20)).permute(0, 2, 3, 1)       # (B, ty, tx, dim)
        t = (t + self.pos_y + self.pos_x).flatten(1, 2)
        cond = torch.stack([torch.log(pixel_nm.to(t.dtype)), torch.log(scale.view(-1) / HEIGHT_SCALE)], 1)
        t = t + self.pitch(cond.to(t.dtype)).unsqueeze(1)          # the network still knows heights in nm
        out = self.norm(self.encoder(t))                           # (B, ty * tx, dim)
        newest = out[:, -self.newest_rows * (WIDTH // 16):]        # tokens of the newest stripe (last rows)
        h = self.trunk(torch.cat([out.mean(1), out.amax(1), newest.mean(1), newest.amax(1)], 1))
        m = self.head_main(h).float()
        lo = self.head_lobe(h).float().view(-1, self.slots, 9)
        cls = self.head_cls(h).float()
        main = torch.stack([0.5 + 60 * torch.sigmoid(m[:, 0]),             # radius nm
                            5 + 40 * torch.sigmoid(m[:, 1]),               # half-angle deg
                            F.softplus(m[:, 2] - 2.0)], 1)                 # plateau radius nm
        c2s2 = F.normalize(lo[..., 6:8], dim=-1, eps=1e-6)
        lobes = torch.stack([torch.sigmoid(lo[..., 0]),
                             75 * torch.tanh(lo[..., 1] / 10), 45 * torch.tanh(lo[..., 2] / 10),
                             F.softplus(lo[..., 3]),
                             1 + 80 * torch.sigmoid(lo[..., 4]), 1 + 80 * torch.sigmoid(lo[..., 5]),
                             c2s2[..., 0], c2s2[..., 1], torch.sigmoid(lo[..., 8])], -1)
        return {"main": main, "lobes": lobes, "cls": cls, "log_err": m[:, 3], "presence_logit": lo[..., 0],
                "_trunk": h}


class TipNetDense(TipNet):
    """TipNet with a dense tip head: the kernel (2hy+1, 2hx+1) is drawn directly as a height map instead of being
    built from apex and lobe parameters (those heads stay: the apex radius and the class are still used).

    Head: trunk vector -> 64 x 11 x 19 -> three upsampling conv blocks (x2 each) -> 88 x 152 -> crop to 81 x 145.
    The map d >= 0 is a depth below the apex (softplus), with the centre pixel forced to 0, so the kernel -d is <= 0
    with its apex at the centre, as the contract requires."""

    def __init__(self, dim: int = 192, depth: int = 6, heads: int = 6, slots: int = SLOTS):
        super().__init__(dim, depth, heads, slots)
        self.dense_in = nn.Linear(2 * dim, 64 * 11 * 19)
        blocks = []
        for cin, cout in ((64, 64), (64, 48), (48, 32)):
            blocks += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU()]
        self.dense = nn.Sequential(*blocks, nn.Conv2d(32, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, pixel_nm: torch.Tensor) -> dict:
        out = super().forward(x, pixel_nm)
        h = out.pop("_trunk")
        g = self.dense(self.dense_in(h).view(-1, 64, 11, 19)).float()[:, 0]       # (B, 88, 152)
        hy, hx = KERNEL_HALF
        g = g[:, 4:4 + 2 * hy + 1, 3:3 + 2 * hx + 1]
        d = F.softplus(g) * 10.0                                                  # nm below the apex
        d = F.relu(d - d[:, hy:hy + 1, hx:hx + 1])                                # centre = apex = 0
        out["kernel"] = -d
        return out


MODELS = {"lobes": TipNet, "dense": TipNetDense}


def build_model(name: str = "lobes") -> TipNet:
    """"lobes": apex + lobe parameters rendered to a kernel (t1_run1); "dense": the kernel drawn directly."""
    return MODELS[name]()


def predicted_kernel(out: dict, pixel_nm: torch.Tensor, tau: float = 0.0) -> torch.Tensor:
    """The model's tip kernel: the dense map if the model has one, else the rendered apex and lobes."""
    if "kernel" in out:
        return out["kernel"]
    return render(out["main"], out["lobes"], pixel_nm, tau=tau)


def effective_radius(main: torch.Tensor) -> torch.Tensor:
    """max(cap radius, plateau radius): the radius the official 3.10 metric compares."""
    return torch.maximum(main[:, 0], main[:, 2])


# ----------------------------------------------------------------------------------------------------------
def _self_check() -> None:
    import time
    from copilot.contracts import render_tip
    rng = np.random.default_rng(0)
    # 1. pack / unpack round trip and the torch renderer == contracts.render_tip, both pixel sizes
    tips = [TipParams(),
            TipParams(23.4, 15.0, 0.0),
            TipParams(12.0, 15.0, 7.5),
            TipParams(2.0, 15.0, 0.0, "cone", (Lobe(-17.0, 9.0, 1.3, 4.2, kind="apex"),)),
            TipParams(2.0, 15.0, 0.0, "cone", (Lobe(0, 0, 0, 13, 8, 0), Lobe(26, 2, 1, 48, 20, 6),
                                               Lobe(52, -2, 2.3, 24, 9, -7), Lobe(-3, 16, 0.2, 8, 6, 8),
                                               Lobe(-5, -15, 0.4, 10, 6, -10))),
            TipParams(2.0, 15.0, 0.0, "cone", (Lobe(0, 0, 0, 35, 5, 90), Lobe(14, -22, 1, 29, 4, 0)))]
    for t in tips:
        assert unpack_tip(pack_tip(t)) == t
    packed = torch.tensor(np.stack([pack_tip(t) for t in tips]), dtype=torch.float64)
    for px in (1.0, 5.0):
        main, lobes = packed_to_render(packed)
        got = render(main, lobes, torch.full((len(tips),), px, dtype=torch.float64)).numpy()
        want = np.stack([render_tip(t, px, KERNEL_HALF) for t in tips])
        err = np.abs(got - want).max()
        assert err < 1e-5, f"renderer differs from contracts.render_tip by {err} nm at {px} nm/px"
    print(f"ok   torch renderer == contracts.render_tip (max diff {err:.1e} nm), {len(tips)} tips, 1 and 5 nm/px")
    # 2. smooth maximum: close to the maximum for small tau, gradients reach every slot
    main, lobes = packed_to_render(packed[4:5].float())
    lobes = lobes.clone().requires_grad_(True)
    k0 = render(main, lobes, torch.ones(1))
    k1 = render(main, lobes, torch.ones(1), tau=0.05)
    assert (k1 - k0).abs().max() < 0.05 * math.log(1 + MAX_LOBES) + 1e-5
    k1.sum().backward()
    assert (lobes.grad[0, :5].abs().sum(-1) > 0).all()
    print("ok   smooth maximum within tau log(K+1) of the maximum; every lobe receives a gradient")
    # 3. kernel loss: zero for identical kernels, clipped depth ignored
    a = render(*packed_to_render(packed.float()), torch.ones(len(tips)))
    relief = torch.full((len(tips),), 10.0)
    assert kernel_l1(a, a, relief).abs().max() == 0
    b = a.clone()
    b[a < -10] -= 5.0
    assert kernel_l1(b, a, relief).abs().max() == 0, "differences below the reachable depth must not count"
    print("ok   kernel loss zero for equal kernels and blind below -relief")
    # 4. model forward / backward on the GPU if there is one; shapes and finite outputs
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = TipNet().to(dev)
    x = torch.from_numpy(rng.standard_normal((4, 2, CONTEXT, WIDTH)).astype(np.float32)).to(dev)
    pix = torch.tensor([1.0, 5.0, 1.0, 5.0], device=dev)
    out = net(x, pix)
    assert out["main"].shape == (4, 3) and out["lobes"].shape == (4, SLOTS, 9) and out["cls"].shape == (4, 5)
    k = render(out["main"], out["lobes"], pix, tau=0.5)
    tgt = render(*packed_to_render(packed[:4].float().to(dev)), pix)
    loss = kernel_l1(k, tgt, torch.full((4,), 30.0, device=dev)).mean()
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    n = sum(p.numel() for p in net.parameters())
    # 5. speed of one training step (batch 32, bf16 autocast) on this device
    opt = torch.optim.AdamW(net.parameters(), 1e-4)
    xb, pb = x.repeat(8, 1, 1, 1), pix.repeat(8)
    tb = tgt.repeat(8, 1, 1)
    for i in range(6):
        if i == 1:
            torch.cuda.synchronize() if dev == "cuda" else None
            t0 = time.perf_counter()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            o = net(xb, pb)
        loss = kernel_l1(render(o["main"], o["lobes"], pb, tau=0.5), tb, torch.full((32,), 30.0, device=dev)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize() if dev == "cuda" else None
    print(f"ok   TipNet {n / 1e6:.2f} M parameters, forward/backward finite on {dev}; "
          f"training step batch 32: {(time.perf_counter() - t0) / 5 * 1000:.0f} ms")
    # 6. dense model: kernel shape, apex 0 at the centre, <= 0 everywhere, gradients reach the stem
    dn = TipNetDense().to(dev)
    o = dn(x, pix)
    hy, hx = KERNEL_HALF
    assert o["kernel"].shape == (4, 2 * hy + 1, 2 * hx + 1) and "_trunk" not in o
    assert (o["kernel"] <= 0).all() and (o["kernel"][:, hy, hx] == 0).all()
    union_l1(o["kernel"], tgt, torch.full((4,), 30.0, device=dev)).mean().backward()
    assert dn.stem[0].weight.grad.abs().sum() > 0
    a = render(*packed_to_render(packed.float()), torch.ones(len(tips)))
    broad = torch.zeros_like(a)                     # a flat-topped, maximally blunt estimate
    rel = torch.full((len(tips),), 10.0)
    assert (union_l1(broad, a, rel) <= 10.0 + 1e-5).all() and (kernel_l1(broad, a, rel) > union_l1(broad, a, rel)).any()
    print(f"ok   TipNetDense {sum(p.numel() for p in dn.parameters()) / 1e6:.2f} M parameters: kernel <= 0, apex 0 at the "
          f"centre, gradients reach the stem; union_l1 bounded by the relief")
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
