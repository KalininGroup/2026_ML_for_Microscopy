"""A small causal CNN that reads the most recent scan lines.

"Causal" means: the output for line y is computed from lines y-32 .. y only. Every
convolution looks at the current line and earlier ones, never later ones, so the
network can be run two ways that give the same numbers:

  TipNet.forward   whole image at once (fast, for training and offline analysis)
  StreamingTipNet  one line at a time, keeping only the few past lines each layer needs
                   (what the online detector uses)

Outputs per line: 1 damage logit, 5 class logits, 1 log tip radius.
"""

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_OUT = 7
# (out_channels, kernel_y, kernel_x, stride_x, dilation_y)
LAYERS = ((16, 3, 5, 2, 1), (32, 3, 5, 2, 1), (32, 3, 3, 1, 2), (48, 3, 3, 2, 4), (48, 3, 3, 1, 8))
IN_CHANNELS = 4
RECEPTIVE_LINES = 1 + sum((ky - 1) * dy for _, ky, _, _, dy in LAYERS)   # 33
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def prepare(trace, retrace, pixel_size_nm):
    """Turn raw lines into network input. Works on (..., lines, columns) tensors;
    every line is processed on its own, so this is causal.

    channels: levelled contact height / 10, its slope along the line,
              trace - retrace, and a constant plane telling the pixel size.
    """
    difference = trace - retrace
    offset = difference.median(dim=-1, keepdim=True).values
    difference = difference - offset
    height = torch.minimum(trace, retrace + offset)   # drops the feedback tail of either direction
    height = height - height.median(dim=-1, keepdim=True).values
    slope = F.pad(height[..., 1:] - height[..., :-1], (0, 1))
    pitch = torch.as_tensor(pixel_size_nm, dtype=trace.dtype, device=trace.device)
    level = torch.log(pitch) / np.log(5.0)        # 0 at 1 nm/px, 1 at 5 nm/px
    if level.dim():                               # one value per scan of a batch
        level = level.reshape(-1, 1, 1)
    plane = torch.zeros_like(height) + level
    return torch.stack([height / 10.0, slope, difference, plane], dim=-3)


class TipNet(nn.Module):
    def __init__(self):
        super().__init__()
        convs, channels = [], IN_CHANNELS
        for out, ky, kx, sx, dy in LAYERS:
            convs.append(nn.Conv2d(channels, out, (ky, kx), stride=(1, sx), dilation=(dy, 1),
                                   padding=(0, kx // 2)))
            channels = out
        self.convs = nn.ModuleList(convs)
        self.head = nn.Sequential(nn.Conv1d(2 * channels, 64, 1), nn.ReLU(), nn.Conv1d(64, N_OUT, 1))

    def forward(self, x):
        """x: (batch, 4, lines, columns) -> (batch, 7, lines)."""
        for conv, (_, ky, _, _, dy) in zip(self.convs, LAYERS):
            x = F.relu(conv(F.pad(x, (0, 0, (ky - 1) * dy, 0))))   # pad earlier lines only
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)
        return self.head(pooled)


class StreamingTipNet:
    """Line-by-line evaluation of a TipNet. step(row) takes a (4, columns) tensor."""

    def __init__(self, net):
        self.net = net.eval()
        self.buffers = [deque(maxlen=(ky - 1) * dy + 1) for _, ky, _, _, dy in LAYERS]

    @torch.no_grad()
    def step(self, row):
        x = row
        for conv, buffer, (_, ky, kx, sx, dy) in zip(self.net.convs, self.buffers, LAYERS):
            buffer.append(x)
            rows = []
            for j in range(ky):                       # oldest tap first
                back = (ky - 1 - j) * dy
                rows.append(buffer[-1 - back] if back < len(buffer) else torch.zeros_like(x))
            stacked = torch.stack(rows, dim=1).unsqueeze(0)          # (1, C, ky, W)
            x = F.relu(F.conv2d(stacked, conv.weight, conv.bias, stride=(1, sx),
                                padding=(0, kx // 2)))[0, :, 0]       # (C_out, W_out)
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)]).reshape(1, -1, 1)
        return self.net.head(pooled)[0, :, 0]


def load_net(name="cnn_v1", device="cpu"):
    net = TipNet()
    net.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location=device, weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def batch_outputs(net, trace, retrace, pixel_size_nm, device="cpu"):
    """Whole-image evaluation: (lines, columns) arrays -> (lines, 7) array. Offline use only;
    the result for each line still depends on that line and earlier ones only."""
    t = torch.as_tensor(np.asarray(trace), dtype=torch.float32, device=device)
    r = torch.as_tensor(np.asarray(retrace), dtype=torch.float32, device=device)
    out = net(prepare(t, r, float(pixel_size_nm)).unsqueeze(0))[0]
    return out.T.cpu().numpy()


# --- damage-type classifier -------------------------------------------------------------
# Looks at a fixed window of lines around the alarm: EVENT_BEFORE lines before it and
# EVENT_AFTER lines from it on. The type is only scored on the last line of a scan, by
# which time all of these lines have been scanned, so nothing here looks ahead.
EVENT_BEFORE, EVENT_AFTER = 128, 96
EVENT_LINES = EVENT_BEFORE + EVENT_AFTER
N_DAMAGE_CLASSES = 4


def event_window(trace, retrace, alarm_line):
    """Cut the classifier window out of (lines, columns) arrays.

    Returns trace and retrace windows of EVENT_LINES lines (zeros where the scan has no
    line) and a 0/1 vector marking which window lines exist.
    """
    n_lines, n_columns = trace.shape
    out = np.zeros((2, EVENT_LINES, n_columns), dtype=np.float32)
    exists = np.zeros(EVENT_LINES, dtype=np.float32)
    lo, hi = alarm_line - EVENT_BEFORE, alarm_line + EVENT_AFTER
    a, b = max(lo, 0), min(hi, n_lines)
    out[0, a - lo:b - lo] = trace[a:b]
    out[1, a - lo:b - lo] = retrace[a:b]
    exists[a - lo:b - lo] = 1.0
    return out[0], out[1], exists


def prepare_event(trace, retrace, exists, pixel_size_nm):
    """(batch, EVENT_LINES, columns) windows -> (batch, 6, EVENT_LINES, columns) input.

    Channels: the four of prepare(), the change of height from the previous line in nm
    (an abrupt tip change shows up here as one bright line), and a 0/1 "line exists" plane.
    """
    x = prepare(trace, retrace, pixel_size_nm)
    mask = exists[:, None, :, None]
    both = mask * F.pad(mask[:, :, :-1], (0, 0, 1, 0))            # this line and the previous one exist
    height = 10.0 * x[:, :1]
    change = (height - F.pad(height[:, :, :-1], (0, 0, 1, 0))).clamp(-8.0, 8.0) * both
    return torch.cat([x * mask, change, mask.expand(-1, 1, -1, x.shape[-1])], dim=1)


class EventNet(nn.Module):
    """Small 2D CNN: window around the alarm -> logits of the four damage types."""

    def __init__(self):
        super().__init__()
        spec = ((24, (3, 7), (1, 2)), (32, (3, 5), (2, 2)), (48, (3, 3), (2, 2)),
                (64, (3, 3), (2, 2)), (64, (3, 3), (2, 1)))
        convs, channels = [], IN_CHANNELS + 2
        for out, kernel, stride in spec:
            convs += [nn.Conv2d(channels, out, kernel, stride=stride,
                                padding=(kernel[0] // 2, kernel[1] // 2)), nn.BatchNorm2d(out), nn.ReLU()]
            channels = out
        self.convs = nn.Sequential(*convs)
        rows = EVENT_LINES // 16                     # line axis is halved four times
        self.head = nn.Sequential(nn.Linear(2 * channels * rows, 96), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(96, N_DAMAGE_CLASSES))

    def forward(self, x):
        x = self.convs(x)                                        # (batch, 64, lines / 16, columns / 16)
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)   # keep the line order
        return self.head(pooled.flatten(1))


def load_event_net(name="event_v1", device="cpu"):
    net = EventNet()
    net.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location=device, weights_only=True))
    return net.to(device).eval()
