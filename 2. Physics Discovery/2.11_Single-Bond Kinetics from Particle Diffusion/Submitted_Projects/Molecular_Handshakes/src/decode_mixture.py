"""Mixture posterior decoder: 7 per-track D-scale nodes x 2 (kon, gamma) multipliers."""
import numpy as np
from bondhmm import forward, posterior

def decode_mixture(model, movie, cheap=True):
    p = model.p
    grid = np.linspace(-3., 3., 7 if cheap else 11)
    rates = ([(.86, 1.10), (1.14, .90)] if cheap else
             [(a, g) for a in (.81, 1.19) for g in (.84, 1.16)])
    lens = movie.tend - movie.tstart
    log_weight = np.full(len(lens), -np.inf)
    result = np.zeros((len(movie.frame), model.N))
    for on, loss in rates:
        q = dict(p, kon=p['kon'] * on, gamma=p['gamma'] * loss)
        for x in grid:
            scale = np.exp(p['sh'] * x - .5 * p['sh'] ** 2)
            args = model._args(q, movie, scale)
            ll = forward(*args) - .5 * x ** 2
            total = np.logaddexp(log_weight, ll)
            w = np.repeat(np.exp(ll - total), lens)[:, None]
            result += w * (posterior(*args) - result)
            log_weight = total
    return result
