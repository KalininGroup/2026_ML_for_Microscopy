"""Evaluation-only data access and independent finite-amplitude forward problem."""
import h5py
import numpy as np
from scipy.constants import elementary_charge
from scipy.special import ive

from .physics import weights
from .setup import REAL, SYNTH, instrument


def grid(protocol):
    a, b, step = protocol["xy_A"]
    axis = np.linspace(a, b, int(round((b-a)/step))+1)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def dense(protocol):
    """Integrate every measured column and only then select scoring pixels."""
    xy = grid(protocol)
    probe = instrument(REAL)
    with h5py.File(REAL, "r") as f:
        z = f["z"][:]
        w = weights(z, protocol["heights_A"], probe)
        planes = np.empty((len(w), len(f["y"]), len(f["x"])))
        for j in range(0, len(f["y"]), 40):
            planes[:, j:j+40] = (f["FrequencyShift"][j:j+40] @ w.T).transpose(2, 0, 1)
        ix, iy = np.rint(xy.T * 10).astype(int)
        assert np.allclose(xy, np.column_stack((f["x"][:][ix], f["y"][:][iy])))
    return {"total": planes[:, iy, ix]}


def terms(x, y):
    """(decay length Å, coefficient eV); the first term alone is bulk."""
    def blob(u, v, w):
        return np.exp(-((x-u)**2 + (y-v)**2)/(2*w**2))
    lobes = sum(blob(u, v, 1.9) for u, v in [(6, 9), (10, 5), (14, 10), (9, 14)])
    core = blob(10, 10, 1.35)
    return [(3.6, -0.65*np.ones_like(x)), (1.25, -0.075*lobes - 0.04*core),
            (0.47, 0.035*lobes + 0.055*core)]


def truth(protocol):
    x, y = grid(protocol).T
    z = np.array(protocol["heights_A"])[:, None]
    bulk, *short = [u * np.exp(-z/l) for l, u in terms(x, y)]
    return dict(total=bulk + sum(short), bulk=bulk, apex=sum(short))


def forward_factor(length, probe):
    """Hz per eV for U0 exp(-z/length); ive = exp(-A/L) I1(A/L)."""
    a = probe.amplitude
    return (probe.f0 * elementary_charge * 1e20 / (probe.k * a * length)
            * ive(1, a / length))


def make_synthetic():
    probe = instrument(REAL)
    axis = np.linspace(0, 19.9, 101)
    z = np.linspace(0, 30, 1201)
    x, y = np.meshgrid(axis, axis)
    model = terms(x, y)
    with h5py.File(REAL, "r") as src, h5py.File(SYNTH, "w") as f:
        f.attrs.update(axis_order="y,x,z", data_description="Clean synthetic exponential mixture",
                       resonance_frequency=probe.f0, resonance_frequency_unit="Hz",
                       oscillation_amplitude=100*probe.amplitude, oscillation_amplitude_unit="pm",
                       spring_constant=probe.k, spring_constant_unit="N/m")
        f["x"], f["y"], f["z"] = axis, axis, z
        src.copy("Noise", f)
        df = sum((u * forward_factor(l, probe))[..., None] * np.exp(-z/l)
                 for l, u in model)
        f["FrequencyShift"] = df.astype("f4")
        current = (0.006 - model[1][1][..., None]) * np.exp(-z/0.44)
        f["Current"] = np.where(z < 3, current, 0).astype("f4")
