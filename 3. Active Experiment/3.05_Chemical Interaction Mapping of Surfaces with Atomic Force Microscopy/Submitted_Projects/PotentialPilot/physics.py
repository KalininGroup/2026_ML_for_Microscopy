"""Finite-amplitude FM-AFM, closest approach in angstroms, force in pN."""
import numpy as np
from scipy.signal import fftconvolve, savgol_filter
from scipy.integrate import cumulative_trapezoid
from scipy.constants import elementary_charge


def reverse_integral(values, dz):
    return cumulative_trapezoid(values[..., ::-1], dx=dz, initial=0)[..., ::-1]


def invert(df, dz, amplitude, k, f0, window=11):
    """Sader-Jarvis with interval-exact singular weights for linear segments."""
    smooth = savgol_filter(df, window, 3, axis=-1) if window else df
    # Integral of t^(-1/2) and t^(1/2) over each interval.
    t = np.arange(df.shape[-1]) * dz
    w = 2 * np.diff(np.sqrt(t))
    right = (2 / 3 * np.diff(t**1.5) - t[:-1] * w) / dz
    c = np.sqrt(amplitude) / (8 * np.sqrt(np.pi))
    b = amplitude**1.5 / np.sqrt(2) / dz
    kernel = np.r_[c * (w - right) + b * w, 0.] + np.r_[0., c * right - b * w]
    # At the upper limit the last sample has no outgoing interval.
    correction = np.r_[0., c * (w - right) + b * w]
    singular = fftconvolve(smooth[..., ::-1], kernel.reshape((1,)*(df.ndim-1)+(-1,)),
                           axes=-1)[..., :len(t)] - smooth[..., -1:] * correction
    force = 200 * k / f0 * (reverse_integral(smooth, dz) + singular[..., ::-1])
    energy = reverse_integral(force, dz) * (1e-22 / elementary_charge)
    return force, energy


def forward(force, dz, amplitude, k, f0):
    """Independent angular quadrature with linear interpolation, valid z only."""
    cosine = np.cos(np.pi * (np.arange(512) + .5) / 512)
    u = amplitude * (1 + cosine) / dz
    index = u.astype(int)
    weights = np.zeros(int(np.ceil(2 * amplitude / dz)) + 1)
    np.add.at(weights, index, cosine * (1 - (u-index)))
    np.add.at(weights, index+1, cosine * (u-index))
    kernel = weights[::-1] * (-f0 / (100 * k * amplitude * len(u)))
    return fftconvolve(force, kernel.reshape((1,)*(force.ndim-1)+(-1,)),
                       mode='valid', axes=-1)


if __name__ == '__main__':
    # Analytical frequency shift of an attractive exponential.
    from scipy.special import ive
    z = np.arange(3001) * .01
    for decay in [.4, 1., 2.]:
        truth = -100 * np.exp(-z / decay)
        df = 28520 / (2080 * 40) * truth * ive(1, .4 / decay)
        params = (.01, .4, 2080, 28520)
        force, energy = invert(df, *params)
        errors = [abs(force[0]/truth[0]-1), abs(energy[0]/(-100*decay*1e-22/elementary_charge)-1),
                  abs(forward(truth, *params)[0]/df[0]-1)]
        print(decay, errors)
        assert max(errors[:2]) < .06 and errors[2] < .001
