"""A label-free estimate of beam spread from three lens-off camera images.

Detector pixelization is integrated analytically for a uniform circular pupil.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
PITCH = 0.056

def disk_cdf(v):
    t = np.clip(v, -1.0, 1.0)
    return 0.5 + (np.arcsin(t) + t * np.sqrt(1 - t * t)) / np.pi

def pixel_moments(center, sigma, pitch=PITCH):
    radius = sigma * np.sqrt(2)
    bins = np.arange(-10, 12) * pitch
    coords = bins[:-1] + pitch / 2
    residual = center % pitch
    p = np.diff(disk_cdf((bins - residual) / radius))
    mean = p @ coords
    return (center + mean - residual, p @ (coords - mean) ** 2)

def infer_radius(row):
    x, y, r = row[4:7]

    def residual(s):
        return pixel_moments(x, s)[1] + pixel_moments(y, s)[1] - r * r
    return brentq(residual, 0.1, 0.25)

def radius_inputs(obs):
    return np.array([infer_radius(row) for row in obs[:3]])

def scale_for(obs, deriv):
    radii = radius_inputs(obs)
    delta = float(np.clip(np.median(radii / deriv['drifts']) - 1, -0.04, 0.04))
    gains = np.array(deriv['scale']) * (1 + delta * np.array(deriv['sensitivity']))
    return (gains, delta, radii)

def adjust(obs, gain):
    values = np.asarray(obs, float).copy()
    values[3:, 6] /= np.broadcast_to(gain, (19,))[3:]
    return [list(map(int, row[:1])) + [row[1], int(row[2])] + list(row[3:]) for row in values]
