"""Common preprocessing of a dI/dV map on the Wong-2020 low-res grid into a fixed (n_bias, 101) image.
Columns are placed at their gate voltage (-50..50 V, 1 V steps); absent columns are NaN."""
import numpy as np
EMAX = 60.0
BIAS = np.linspace(-75.0, 74.6, 188)
SEL = np.abs(BIAS) <= EMAX
GATE = np.linspace(-50.0, 50.0, 101)

def prep_map(didv, bias, gate):
    M = np.clip(np.asarray(didv, float)[SEL], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    out = np.full((SEL.sum(), len(GATE)), np.nan, np.float32)
    j = np.clip(np.round(np.asarray(gate) - GATE[0]).astype(int), 0, len(GATE) - 1)
    out[:, j] = M
    return out
prep_map.shape = (int(SEL.sum()), len(GATE))
