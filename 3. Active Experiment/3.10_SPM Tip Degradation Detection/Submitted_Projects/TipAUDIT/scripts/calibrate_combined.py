"""Set the constants of CombinedDetector from the real TRAINING scans only.

    .\\py.cmd scripts\\calibrate_combined.py cnn_v2

CombinedDetector raises the alarm when the spike ratio exceeds t_spike OR the network
score (lowest damage logit of the last K lines, minus the scan's own start-up excess)
exceeds t_cnn. The official rule tolerates 1 false alarm on the 30 clean training scans,
so for each K and each candidate t_spike this script takes the lowest t_cnn that keeps
the two alarms TOGETHER within that budget, then keeps the setting with the lowest mean
detection latency on the training scans (ties: median). Validation scans are not read.
Writes models/combined.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet.detectors import SpikeDetector, first_possible_onset
from tipdet.evaluation import blind_info
from tipdet.io import load_manifest, load_scan
from tipdet.model import MODEL_DIR, RECEPTIVE_LINES, batch_outputs, load_net

K_GRID = (1, 3, 5, 8)
EVENT_MODEL = "event_v1"   # damage-type classifier used after the alarm (train_event_classifier.py)
N_SPIKE_CANDIDATES = 4      # highest clean spike peaks tried as t_spike (plus: spike off)


def spike_ratios(entry):
    """Per-line spike ratio (0 before an alarm is possible)."""
    trace, retrace = load_scan(entry)
    detector = SpikeDetector(blind_info(entry))
    for y in range(trace.shape[0]):
        detector.step(y, trace[y], retrace[y])
    ratio = np.array([row[3] for row in detector.explain])
    ratio[:detector.start + 1] = 0.0
    return ratio


def rolling_min(x, k):
    out = x.copy()
    for j in range(1, k):
        out[:, j:] = np.minimum(out[:, j:], x[:, :-j])
    out[:, :k - 1] = -60.0
    return out


def first_crossing(stat, threshold, start):
    hit = stat > threshold
    hit[:, :start] = False
    return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)


def latencies(flag, onset, n_lines):
    """Official latency of damaged scans: flag - onset, or n_lines - onset if premature or missed."""
    valid = flag >= onset
    return np.where(valid, flag - onset, n_lines - onset), valid, (flag >= 0) & ~valid


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "cnn_v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entries = load_manifest("train")
    n_lines = entries[0]["n_lines"]
    start = first_possible_onset(n_lines)
    with ProcessPoolExecutor(8) as pool:
        ratio = np.array(list(pool.map(spike_ratios, entries)))
    net = load_net(name, device)
    logit = np.array([batch_outputs(net, *load_scan(e), e["pixel_size_nm"], device)[:, 0] for e in entries],
                     dtype=np.float64)
    cls = np.array([e["label"]["degradation_class"] for e in entries])
    onset = np.array([e["label"]["onset_line"] for e in entries])
    clean, damaged = cls == 0, cls > 0

    # Start-up level: the network's median score on the lines before any onset is possible.
    startup = np.median(logit[:, RECEPTIVE_LINES:start], axis=1)
    typical_startup = float(np.median(startup[clean]))
    adjusted = logit - np.maximum(0.0, startup - typical_startup)[:, None]

    spike_peak = ratio[:, start:].max(axis=1)
    candidates = [np.inf] + sorted(spike_peak[clean], reverse=True)[:N_SPIKE_CANDIDATES]
    best = None
    print("   K  t_spike   t_cnn  valid/premature/missed   mean  median   (training scans)")
    for k in K_GRID:
        smooth = rolling_min(adjusted, k)
        cnn_peak = smooth[:, start:].max(axis=1)
        for t_spike in candidates:
            spent = clean & (spike_peak > t_spike)            # clean scans the spike alarm would flag
            if spent.sum() > 1:
                continue
            others = np.sort(cnn_peak[clean & ~spent])[::-1]
            t_cnn = float(others[0] if spent.sum() == 1 else others[1])
            a, b = first_crossing(ratio, t_spike, start), first_crossing(smooth, t_cnn, start)
            flag = np.where((a >= 0) & (b >= 0), np.minimum(a, b), np.maximum(a, b))
            lat, valid, premature = latencies(flag[damaged], onset[damaged], n_lines)
            print(f"  {k:2d}  {t_spike:7.2f}  {t_cnn:6.2f}  {valid.sum():5d}/{premature.sum()}/"
                  f"{(~valid).sum() - premature.sum():<12d}  {lat.mean():5.1f}  {np.median(lat):6.1f}")
            key = (float(lat.mean()), float(np.median(lat)))
            if np.isfinite(t_spike) and (best is None or key < best[0]):
                best = (key, {"model": name, "k": k, "t_spike": float(t_spike), "t_cnn": t_cnn,
                              "typical_startup": typical_startup, "event_model": EVENT_MODEL})
    settings = best[1]
    (MODEL_DIR / "combined.json").write_text(json.dumps(settings, indent=2) + "\n")
    print("chosen:", settings)


if __name__ == "__main__":
    main()
