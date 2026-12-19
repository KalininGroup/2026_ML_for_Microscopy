"""Physical feature extraction, vocabulary, and deterministic RNG streams for A4."""
import hashlib
import math

import cascade_hunters as ch
import numpy as np
from scipy.ndimage import gaussian_filter1d

VB_FINE = np.linspace(-60.0, 60.0, 145, dtype=np.float64)  # 144 intervals of 0.8333... mV
VG_FINE = np.linspace(-27.0, 27.0, 55, dtype=np.float64)   # 54 intervals of 1.0 V
COL_FLOOR_NS = 1e-3
LOG_OFFSET = 0.10
BIAS_SMOOTH_SIGMA = 1.0
GATE_SMOOTH_SIGMA = 0.65
FEATURE_DIM = 36 * 27 + 8 * 54 + 72  # 972 + 432 + 72 = 1476

PERT_BOUNDS = (0.5, 0.03, 0.5)  # (b [V], a [dimless], d [mV])
PERT_STDS = tuple(bound / math.sqrt(3.0) for bound in PERT_BOUNDS)
R_VALUES = (0.7, 0.8, 0.9)
THETA_CENTER = 1.05
THETA_SCALE = 0.02
EPS_CENTER = 7.0
EPS_SCALE = 1.0
THETA_BOUNDS = (1.00, 1.10)
EPS_BOUNDS = (4.0, 10.0)


def load_vocabulary():
    """Return sorted unique (86, 3) float64 array of (theta, eps, w0w1) and r_values."""
    rows = ch.theory_index()
    triples = sorted(
        {(round(float(r["theta"]), 6), round(float(r["eps"]), 6), round(float(r["w0w1"]), 6)) for r in rows}
    )
    if len(triples) != len(rows) or len(triples) != 86:
        raise ValueError(f"Expected 86 unique material triples, got {len(triples)} from {len(rows)} rows")
    vocab = np.asarray(triples, dtype=np.float64)
    r_vals = tuple(sorted({round(float(v), 6) for v in vocab[:, 2]}))
    if r_vals != R_VALUES:
        raise ValueError(f"Unexpected w0w1 support: {r_vals}")
    return vocab, r_vals


def triple_to_class_idx(vocab, theta, eps, w0w1):
    """Map a (theta, eps, w0w1) triple to its exact lexical class index in vocab."""
    diff = np.abs(vocab - np.array([float(theta), float(eps), float(w0w1)], dtype=np.float64))
    matches = np.where((diff[:, 0] < 1e-6) & (diff[:, 1] < 1e-6) & (diff[:, 2] < 1e-6))[0]
    if len(matches) != 1:
        raise ValueError(f"Material triple ({theta}, {eps}, {w0w1}) matched {len(matches)} vocabulary entries")
    return int(matches[0])


def r_to_idx(w0w1):
    """Map a w0w1 value to its lexical index in R_VALUES."""
    for idx, val in enumerate(R_VALUES):
        if abs(float(w0w1) - val) < 1e-6:
            return idx
    raise ValueError(f"Unsupported w0w1 value: {w0w1}")


def child_rng(base_seed, role, parent_idx=0, view_idx=0):
    """Deterministic SHA-256 child Generator independent of Python HASHSEED."""
    tag = f"a4/{int(base_seed)}/{role}/{int(parent_idx)}/{int(view_idx)}".encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(tag).digest()[:16], "big")
    return np.random.default_rng(entropy)


def sample_perturbation(parent_idx, base_seed=4101, role="train_aug", scale=1.0):
    """Draw independent symmetric continuous incremental perturbation u = (b, a, d)."""
    rng = child_rng(base_seed, role, parent_idx, view_idx=1)
    b = float(rng.uniform(-PERT_BOUNDS[0] * scale, PERT_BOUNDS[0] * scale))
    a = float(rng.uniform(-PERT_BOUNDS[1] * scale, PERT_BOUNDS[1] * scale))
    d = float(rng.uniform(-PERT_BOUNDS[2] * scale, PERT_BOUNDS[2] * scale))
    return b, a, d


def standardize_u(u):
    """Standardize perturbation u = (b, a, d) by theoretical Uniform(-L, L) stds."""
    arr = np.asarray(u, dtype=np.float64)
    stds = np.asarray(PERT_STDS, dtype=np.float64)
    return arr / stds


def interp_axis0(x_src, y_src, x_q):
    """Vectorized 1D linear interpolation along axis 0 of 2D array y_src (N0, N1)."""
    x_src = np.asarray(x_src, dtype=np.float64)
    y_src = np.asarray(y_src, dtype=np.float64)
    x_q = np.asarray(x_q, dtype=np.float64)
    xq = np.clip(x_q, x_src[0], x_src[-1])
    idx = np.searchsorted(x_src, xq, side="right") - 1
    idx = np.clip(idx, 0, len(x_src) - 2)
    x0 = x_src[idx]
    x1 = x_src[idx + 1]
    w = ((xq - x0) / (x1 - x0))[:, None]
    return (1.0 - w) * y_src[idx] + w * y_src[idx + 1]


def _compute_cells(bias, gate, didv, b=0.0, a=0.0, d=0.0, verify_support=False):
    """Shared resampling, per-column normalization, and log-cell construction."""
    bias = np.asarray(bias, dtype=np.float64)
    gate = np.asarray(gate, dtype=np.float64)
    didv = np.asarray(didv, dtype=np.float64)

    if bias.ndim != 1 or gate.ndim != 1 or didv.shape != (len(bias), len(gate)):
        raise ValueError(f"Incompatible shapes: bias={bias.shape}, gate={gate.shape}, didv={didv.shape}")
    if len(bias) < 2 or len(gate) < 2:
        raise ValueError("Need at least two grid points per axis")
    if bias[1] < bias[0]:
        bias = bias[::-1]
        didv = didv[::-1, :]
    if gate[1] < gate[0]:
        gate = gate[::-1]
        didv = didv[:, ::-1]
    if not (np.all(np.diff(bias) > 0) and np.all(np.diff(gate) > 0)):
        raise ValueError("Physical axes must be strictly monotonic")

    vb_q = VB_FINE - float(d)
    vg_q = (VG_FINE - float(b)) / (1.0 + float(a))

    if verify_support:
        if vb_q[0] < bias[0] - 1e-9 or vb_q[-1] > bias[-1] + 1e-9:
            raise ValueError(f"Bias query [{vb_q[0]:.3f}, {vb_q[-1]:.3f}] outside [{bias[0]:.3f}, {bias[-1]:.3f}]")
        if vg_q[0] < gate[0] - 1e-9 or vg_q[-1] > gate[-1] + 1e-9:
            raise ValueError(f"Gate query [{vg_q[0]:.3f}, {vg_q[-1]:.3f}] outside [{gate[0]:.3f}, {gate[-1]:.3f}]")

    # 1) Resample along bias per original measured gate column
    didv_b = interp_axis0(bias, didv, vb_q)  # (145, n_gate)
    # 2) Nonnegative clip + per-column normalization BEFORE gate interpolation (cancels col jitter & tip glitches)
    pos_b = np.maximum(didv_b, 0.0)
    col_scale = pos_b.mean(axis=0, keepdims=True) + COL_FLOOR_NS
    norm_b = pos_b / col_scale
    # 3) Antialiased bias smoothing
    smooth_b = gaussian_filter1d(norm_b, sigma=BIAS_SMOOTH_SIGMA, axis=0, mode="nearest")
    # 4) Resample along gate onto common interior grid
    map_bg = interp_axis0(gate, smooth_b.T, vg_q).T  # (145, 55)
    # 5) Variance-stabilizing log transform & trapezoidal cell average -> (144, 54)
    log_bg = np.log(np.maximum(map_bg, 0.0) + LOG_OFFSET)
    cells = 0.25 * (log_bg[:-1, :-1] + log_bg[1:, :-1] + log_bg[:-1, 1:] + log_bg[1:, 1:])
    return cells


def extract_features(bias, gate, didv, b=0.0, a=0.0, d=0.0, verify_support=False):
    """Extract 1,476-D physical multi-scale pooled log-conductance features using one identical path."""
    cells = _compute_cells(bias, gate, didv, b=b, a=a, d=d, verify_support=verify_support)
    # Channel 1: Full 2D map (36 bias x 27 gate = 972) with gate antialiasing before 2x pooling
    c_gate = gaussian_filter1d(cells, sigma=GATE_SMOOTH_SIGMA, axis=1, mode="nearest")
    f_2d = c_gate.reshape(36, 4, 27, 2).mean(axis=(1, 3)).ravel()
    # Channel 2: Fermi-level cascade strip |V_b| <= 10 mV (rows 60:84 -> 8 bias x 54 gate = 432)
    f_fermi = cells[60:84, :].reshape(8, 3, 54).mean(axis=1).ravel()
    # Channel 3: Gate-averaged fine bias DOS spectrum (72 bias bins across [-60, 60] mV)
    f_dos = cells.reshape(72, 2, 54).mean(axis=(1, 2)).ravel()
    feat = np.concatenate([f_2d, f_fermi, f_dos]).astype(np.float64, copy=False)
    if feat.shape != (FEATURE_DIM,) or not np.isfinite(feat).all():
        raise ValueError("Invalid or non-finite feature vector")
    return feat


def extract_masked_features(bias, gate, didv, mu_x, mask_mode):
    """Diagnostic-only physical gate support masking preserving 1,476-D coordinate alignment.

    mask_mode:
      - 'narrow_21V': withhold |V_g| > 21.0 V (outer 3 bins/side in 27-bin 2D, outer 6 bins/side in 54-bin Fermi)
      - 'oneside_pos': artificial sensitivity check withholding V_g < 0 V (bins 0..12 in 2D, 0..26 in Fermi)
    """
    cells = _compute_cells(bias, gate, didv, b=0.0, a=0.0, d=0.0, verify_support=False)
    c_gate = gaussian_filter1d(cells, sigma=GATE_SMOOTH_SIGMA, axis=1, mode="nearest")
    f_2d = c_gate.reshape(36, 4, 27, 2).mean(axis=(1, 3)).copy()
    f_fermi = cells[60:84, :].reshape(8, 3, 54).mean(axis=1).copy()

    mu_2d = mu_x[:972].reshape(36, 27)
    mu_fermi = mu_x[972:1404].reshape(8, 54)

    if mask_mode == "narrow_21V":
        f_2d[:, :3] = mu_2d[:, :3]
        f_2d[:, -3:] = mu_2d[:, -3:]
        f_fermi[:, :6] = mu_fermi[:, :6]
        f_fermi[:, -6:] = mu_fermi[:, -6:]
        f_dos = cells[:, 6:48].reshape(72, 2, 42).mean(axis=(1, 2)).ravel()
    elif mask_mode == "oneside_pos":
        f_2d[:, :13] = mu_2d[:, :13]
        f_fermi[:, :27] = mu_fermi[:, :27]
        f_dos = cells[:, 27:].reshape(72, 2, 27).mean(axis=(1, 2)).ravel()
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode}")

    feat = np.concatenate([f_2d.ravel(), f_fermi.ravel(), f_dos]).astype(np.float64, copy=False)
    if feat.shape != (FEATURE_DIM,) or not np.isfinite(feat).all():
        raise ValueError("Invalid masked feature vector")
    return feat
