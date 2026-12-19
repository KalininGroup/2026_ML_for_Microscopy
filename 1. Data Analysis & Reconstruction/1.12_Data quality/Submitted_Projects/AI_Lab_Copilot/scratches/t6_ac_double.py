"""Track T: last bounded double-tip run (supervisor 2026-12-16 12:25): t5's synthetic training plus a 4th input channel,
the window's own autocorrelation.

    conda run -n microhack --no-capture-output python scratches/t6_ac_double.py smoke   # self-check + 40 steps
    conda run -n microhack --no-capture-output python scratches/t6_ac_double.py run     # 15,000 steps

Channel 4: normalised 2-D autocorrelation of the trace channel over the whole window (rows median-free, zero-padded
FFT, divided by the overlap count and by the zero-lag value), lags -64..63 rows x -256..255 columns, zero lag at
(64, 256), times 5 so it has about the spread of the other channels. A second apex at offset d puts a peak at +-d
(the autocorrelation is symmetric; which side is real must come from the image channels). Computed inside the
model, so training, synthesis and evaluation are those of t5 unchanged (same marks). The first stem convolution gets a
4th input whose weights start at zero: at step 0 the model is exactly t5's start (t3_doubletip backbone).
Result: results/track_t/t5_synth_double_ac.json, weights <data>/learned/runs/t5_synth_ac.pt.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5                                         # noqa: E402
from copilot.learned.tipnet import CONTEXT, HEIGHT_SCALE, WIDTH      # noqa: E402

AC_GAIN = 5.0


def autocorr(a: torch.Tensor) -> torch.Tensor:
    """a (B, H, W) float -> (B, H, W): normalised autocorrelation, lag (dy, dx) at (H//2 + dy, W//2 + dx)."""
    B, H, W = a.shape
    f = torch.fft.rfft2(a.float(), s=(2 * H, 2 * W))
    ac = torch.fft.irfft2(f.real ** 2 + f.imag ** 2, s=(2 * H, 2 * W))
    one = torch.fft.rfft2(torch.ones(1, H, W, device=a.device), s=(2 * H, 2 * W))
    n = torch.fft.irfft2(one.real ** 2 + one.imag ** 2, s=(2 * H, 2 * W)).round().clamp(min=1)
    ac = torch.roll(ac / n, (H // 2, W // 2), (1, 2))[:, :H, :W]       # lags -H/2..H/2-1, -W/2..W/2-1
    return ac / ac[:, H // 2, W // 2].clamp(min=1e-6).view(-1, 1, 1)


class NetAC(t5.Net):
    def __init__(self):
        super().__init__()
        old = self.stem[0]
        self.stem[0] = nn.Conv2d(4, old.out_channels, 3, stride=old.stride, padding=1)

    @staticmethod
    def adapt(sd):
        sd = dict(sd)
        w = sd["stem.0.weight"]
        sd["stem.0.weight"] = torch.cat([w, torch.zeros_like(w[:, :1])], 1)
        return sd

    def forward(self, x, px):
        """As TipNet.forward up to the trunk, with the autocorrelation as 4th stem channel."""
        scale = x.flatten(1).std(1).view(-1, 1, 1, 1) + 0.3
        ac = AC_GAIN * autocorr(x[:, 0].float())[:, None].to(x.dtype)
        z = torch.cat([torch.cat([x, x[:, :1] - x[:, 1:2]], 1) / scale, ac], 1)
        t = self.stem(z.clamp(-20, 20)).permute(0, 2, 3, 1)
        t = (t + self.pos_y + self.pos_x).flatten(1, 2)
        cond = torch.stack([torch.log(px.to(t.dtype)), torch.log(scale.view(-1) / HEIGHT_SCALE)], 1)
        t = t + self.pitch(cond.to(t.dtype)).unsqueeze(1)
        out = self.norm(self.encoder(t))
        newest = out[:, -self.newest_rows * (WIDTH // 16):]
        h = self.trunk(torch.cat([out.mean(1), out.amax(1), newest.mean(1), newest.amax(1)], 1)).float()
        return self.pos(h), self.dz(h)[:, 0]


def self_check():
    dev = t5.DEV
    # a periodic pattern repeated at offset (dy, dx) = (3, 10): autocorrelation peaks at +-(3, 10), 1 at zero lag
    g = torch.Generator().manual_seed(0)
    base = torch.randn(1, CONTEXT, WIDTH, generator=g)
    a = (base + torch.roll(base, (3, 10), (1, 2))).to(dev)
    ac = autocorr(a)[0]
    H, W = CONTEXT // 2, WIDTH // 2
    assert abs(float(ac[H, W]) - 1) < 1e-4
    assert float(ac[H + 3, W + 10]) > 0.4 and float(ac[H - 3, W - 10]) > 0.4 and abs(float(ac[H + 3, W - 10])) < 0.1
    # the 4-channel model with adapted t3 weights answers exactly as the 3-channel one at the start
    torch.manual_seed(0)
    sd = torch.load(t5.ROOT / "copilot/learned/models/t3_doubletip.pt", weights_only=True)
    sd = sd.get("model", sd)
    n3, n4 = t5.Net().to(dev).eval(), NetAC().to(dev).eval()
    n3.load_state_dict(sd, strict=False); n4.load_state_dict(NetAC.adapt(sd), strict=False)
    n4.pos.load_state_dict(n3.pos.state_dict()); n4.dz.load_state_dict(n3.dz.state_dict())
    x = torch.randn(4, 2, CONTEXT, WIDTH, device=dev)
    px = torch.tensor([1.0, 5.0, 1.0, 5.0], device=dev)
    with torch.no_grad():
        p3, p4 = n3(x, px)[0], n4(x, px)[0]
    assert torch.allclose(p3, p4, atol=1e-4), float((p3 - p4).abs().max())
    print("autocorrelation and start-equals-t3: ok", flush=True)


if __name__ == "__main__":
    t5.self_check()
    self_check()
    if "smoke" in sys.argv:
        t5.main(40, 600, 128, "_ac_smoke", NetAC)
        print("all checks passed")
    elif "run" in sys.argv:
        t5.main(15000, 32000, 1500, "_ac", NetAC)
