"""Phase 2: U-Net predicting a residual on the biharmonic pre-fill (mean) and a log-variance, per pixel."""
from core import *
import torch, torch.nn as nn, torch.nn.functional as F
DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

def block(i, o, p=0.):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, padding_mode="replicate"), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1, padding_mode="replicate"), nn.GroupNorm(8, o), nn.SiLU(), nn.Dropout2d(p))
class UNet(nn.Module):
    """inputs: biharmonic fill, linear fill, mask, modality flag [, prev frame, prev-valid flag, prev mask]
    inc=5: biharmonic fill, linear fill, mask, modality flag, lattice part (STEM with periodic constraint)"""
    def __init__(s, inc=4, b=32, p=.05):
        super().__init__(); c = [b, 2*b, 4*b, 6*b]; s.inc = inc
        s.d = nn.ModuleList([block(inc if i == 0 else c[i-1], c[i], p if i > 1 else 0) for i in range(4)])
        s.mid = block(c[3], c[3], p)
        s.u = nn.ModuleList([block(c[3]+c[3], c[2], p), block(c[2]+c[2], c[1]), block(c[1]+c[1], c[0]), block(c[0]+c[0], c[0])])
        s.out = nn.Conv2d(c[0], 2, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x):
        h, sk = x, []
        for d in s.d: h = d(h); sk.append(h); h = F.avg_pool2d(h, 2)
        h = s.mid(h)
        for u, k in zip(s.u, sk[::-1]): h = u(torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), k], 1))
        o = s.out(h); return x[:, :1] + o[:, :1], o[:, 1:].clamp(-12, 6)         # mean, log-variance (normalised units)

def ssim_loss(g, r, rng):
    """1-SSIM map with the same 7x7 uniform window as the official metric (training loss only)."""
    a = lambda t: F.avg_pool2d(t, 7, 1); n = 49/48
    mg, mr = a(g), a(r); vg, vr, c = (a(g*g)-mg*mg)*n, (a(r*r)-mr*mr)*n, (a(g*r)-mg*mr)*n
    c1, c2 = (.01*rng)**2, (.03*rng)**2
    return 1-((2*mg*mr+c1)*(2*c+c2))/((mg*mg+mr*mr+c1)*(vg+vr+c2))

def lattice_loss(g, r, m):
    """Squared log-ratio of lattice-peak energy (predicted / true) inside the holes. Peaks: bins of the first graphene ring
    (period 11-16 px) where the TRUE spectrum stands out (> 2.5 x ring median). Training loss only."""
    H, W = g.shape[-2:]; D = g.device; w = torch.hann_window(H, device=D)[:, None]*torch.hann_window(W, device=D)[None]
    fr = torch.hypot(torch.fft.fftfreq(H, device=D)[:, None], torch.fft.rfftfreq(W, device=D)[None]); ring = (fr > 1/16) & (fr < 1/11)
    n = m.sum((2, 3), keepdim=True).clamp(min=1); mu = (g*m).sum((2, 3), keepdim=True)/n
    P = lambda a: (torch.fft.rfft2((a-mu)*m*w).abs()**2)[:, 0][:, ring]
    T, R = P(g), P(r); k = (T > 6.25*T.median(1, keepdim=True).values).float(); e = 1e-3*T.mean(1)+1e-6
    return (torch.log(((R*k).sum(1)+e)/((T*k).sum(1)+e))**2).mean()

def make_input(b, l, m, mod):
    return torch.cat([b, l, m, torch.full_like(m, 0.)+mod], 1)

def prepare(x, m):
    """Normalise with MEASURED pixels only, then pre-fill. x must not contain the truth under m."""
    from make_bank import prefill
    mu = x[~m].mean(); sd = x[~m].std()+1e-6*max(1, abs(mu)); b, l = prefill(x, m)
    f = lambda a: np.clip((np.where(m, a, x)-mu)/sd, -60, 60).astype(np.float32); return f(b), f(l), mu, sd

def lattice_in(x, m, b, sd):
    return np.clip(lattice_part(x, m, b)/sd, -60, 60).astype(np.float32)

@torch.no_grad()
def predict(models, x, m, mod, extra=None, pre=None, mc=0):
    """Ensemble prediction. Returns mean (measured pixels copied back exactly), aleatoric std, epistemic std."""
    b, l, mu, sd, *q = pre or prepare(x, m); H, W = x.shape; ph, pw = (-H) % 16, (-W) % 16
    t = lambda a: F.pad(torch.from_numpy(np.asarray(a, np.float32))[None, None], (0, pw, 0, ph), mode="replicate")
    I = make_input(t(b), t(l), t(m), float(mod))
    if models[0].inc == 5: extra = q or [lattice_in(x, m, b*sd+mu, sd)]             # networks trained with the lattice input
    if extra is not None: I = torch.cat([I]+[t(e) for e in extra], 1)
    I = I.to(DEV); M, V = [], []
    for net in models:
        net.eval()
        if mc:
            for q in net.modules():
                if isinstance(q, nn.Dropout2d): q.train()
        for _ in range(max(mc, 1)):
            a, v = net(I); M.append(a[0, 0, :H, :W].float().cpu().numpy()); V.append(np.exp(v[0, 0, :H, :W].float().cpu().numpy()))
    M, V = np.array(M, float), np.array(V, float)
    mean = np.where(m, M.mean(0)*sd+mu, x)
    return mean, np.where(m, np.sqrt(V.mean(0))*sd, 0), np.where(m, M.std(0)*sd, 0)

def load(name):
    c = torch.load(ROOT/f"models/{name}.pt", map_location=DEV, weights_only=True); n = UNet(**c["cfg"]).to(DEV); n.load_state_dict(c["sd"]); return n.eval()

def apply_cal(s, measured, m, cal, key="scale"):
    """Calibrated std: scale * sqrt(std^2 + floor^2), floor given as a fraction of the measured value range. Zero on measured pixels."""
    return s if not cal else np.where(m, cal[key]*np.sqrt(s**2+(cal.get("floor", 0)*np.ptp(measured))**2), 0)

_nets = {}
def reconstruct(image, mask, modality="SICM", calibrated=False, lattice_beta=.25):
    """One call for a new image (mask: True = missing, any value in the holes). Returns the filled image and a std per pixel.
    The std is the RAW network output by default: our calibration does not transfer to another dataset (90 % intervals cover 82 %
    of the held-out pixels with it, 90 % without). Use calibrated=True only for data like the validation scenes.
    STEM: periodic constraint, lattice_beta x the lattice part of the fill is added in the holes (0.25 chosen on validation on
    18 Dec; 0.5 keeps more of the lattice amplitude for about 0.03 dB; 0 = network only)."""
    import json
    st = modality == "STEM"; nets = _nets.get(modality) or _nets.setdefault(modality, [load(n) for n in json.load(open(ROOT/"models/final.json"))[modality]])
    x = np.where(mask, 0, image).astype(float); mean, a, e = predict(nets, x, mask, st); s = np.sqrt(a**2+e**2)
    if st and lattice_beta: mean = np.where(mask, mean+lattice_beta*lattice_of(mean), mean)
    return mean, apply_cal(s, x[~mask], mask, json.load(open(ROOT/"results/calibration.json"))[modality]) if calibrated else s
