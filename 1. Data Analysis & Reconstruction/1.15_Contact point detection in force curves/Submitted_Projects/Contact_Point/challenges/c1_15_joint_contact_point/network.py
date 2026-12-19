"""The joint network: the colleague's idea and architecture (dilated 1-D residual network, probability over the contact position plus 'no contact', ensemble of three), wider, with two outputs
(first touch, snap-in minimum) and with what the file says about the lever (height scale, ringing period, points per curve) as further inputs. prepare() is the only way in, for simulated and real curves alike."""
import math, torch, torch.nn as nn
L, N = 320, 612; SIG = 1.0


def prepare(x, P=None, period=None, raw=None):
    """x (n, >=320): deflection minus free wave, sample 306 = lowest free position, any unit; P (n or 1, >=320) free position in nm if x is in nm, period = ringing period of the lever (samples of 612), raw = points per curve in the file; None = not known"""
    x = x[:, :L].float(); n, dv = len(x), x.device; b = x[:, 10:70].median(1, keepdim=True)[0]; y = x - b; s = y.abs().kthvalue(L - 3, 1, keepdim=True)[0] + 1e-6; t = torch.arange(L, device=dv)[None]; z = torch.zeros(n, L, device=dv)
    far = y[:, 10:110]; q = torch.arange(100., device=dv)[None] - 49.5; sl = (far * q).sum(1, keepdim=True) / (q * q).sum(); r = (far - far.mean(1, keepdim=True) - sl * q).std(1, keepdim=True) + 1e-3 * s
    yd = y - far.mean(1, keepdim=True) - sl * (t - 59.5); sd = yd.abs().kthvalue(L - 3, 1, keepdim=True)[0] + 1e-6          # the same curve without the tilt seen far from the surface
    one = lambda v, f: z if v is None else z + f(torch.as_tensor(v, device=dv, dtype=torch.float32).reshape(-1, 1)); dp = None if P is None else (P[:, :L] - P[:, :L].amin(1, keepdim=True)).expand(n, L)
    return torch.stack([(y / s).clamp(-3, 3), torch.asinh(y / r) / 3, torch.cos(2 * math.pi * t / N).expand(n, L), z if P is None else torch.asinh(y * 5) / 4, z if P is None else torch.asinh(dp / 5) / 3, z + (P is not None),
                        one(period, lambda v: torch.log(v / 35)), z + (period is not None), one(raw, lambda v: torch.log(v / 300)), z + (raw is not None), (z + torch.log(r / s)) / 4, (yd / sd).clamp(-3, 3), torch.asinh(yd / r) / 3], 1)


class Block(nn.Module):
    def __init__(s, ch, d): super().__init__(); s.c1 = nn.Conv1d(ch, ch, 5, padding=2 * d, dilation=d); s.c2 = nn.Conv1d(ch, ch, 1); s.n = nn.GroupNorm(8, ch); s.a = nn.GELU()
    def forward(s, x): return x + s.c2(s.a(s.n(s.c1(x))))


class Net(nn.Module):
    """logits (n, 2, 321): for first touch and for the snap-in minimum, 320 positions and 'no contact'"""
    def __init__(s, ch=96, c_in=13): super().__init__(); s.inp = nn.Conv1d(c_in, ch, 7, padding=3); s.body = nn.Sequential(*[Block(ch, d) for d in (1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32, 1, 2)]); s.head = nn.Conv1d(ch, 2, 1); s.none = nn.Linear(2 * ch, 1)
    def forward(s, x): f = s.body(s.inp(x)); g = s.none(torch.cat([f.mean(-1), f.amax(-1)], 1)); return torch.cat([s.head(f), g[:, None].expand(-1, 2, -1)], 2).float()


def target(t):
    """(n,) position, -1 = none -> (n, 321)"""
    i = torch.arange(L, device=t.device)[None]; p = torch.exp(-.5 * ((i - t[:, None]) / SIG) ** 2); p = p / p.sum(1, keepdim=True).clamp(min=1e-9); no = (t < 0)[:, None]; return torch.cat([torch.where(no, 0., p), no.float()], 1)


def read(prob):
    """(n, 2, 321) -> position = median of the posterior (smallest expected error), spread = expected distance from it (samples), probability of no contact; each (n, 2)"""
    no = prob[..., L]; p = prob[..., :L] / (1 - no[..., None]).clamp(min=1e-9); c = p.cumsum(-1); i = (c < .5).sum(-1).clamp(max=L - 1); prev = torch.where(i > 0, c.gather(-1, (i - 1).clamp(min=0)[..., None])[..., 0], 0.)
    m = i - .5 + (.5 - prev) / p.gather(-1, i[..., None])[..., 0].clamp(min=1e-9); return m, (p * (torch.arange(L, device=p.device) - m[..., None]).abs()).sum(-1), no


@torch.no_grad()
def predict(nets, inp, batch=8192):
    """mean posterior of the ensemble, then read()"""
    out = []
    for k in range(0, len(inp), batch): out.append(sum(torch.softmax(m(inp[k:k + batch]), -1) for m in nets) / len(nets))
    return read(torch.cat(out))


def load(path, device='cpu'):
    ck = torch.load(path, map_location=device); nets = []
    for sd in ck['members']: m = Net(ck['ch']).to(device); m.load_state_dict({k: v.float() for k, v in sd.items()}); nets.append(m.eval())
    return nets
