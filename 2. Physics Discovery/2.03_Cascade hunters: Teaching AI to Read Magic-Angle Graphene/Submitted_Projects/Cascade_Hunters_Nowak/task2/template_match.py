"""One cheap alternative: forward templates with bounded measurement nuisance fits.

No learned weights, dev labels or measured twist angles enter fitting. This is a
prototype: interpolation of rendered templates approximates nonlinear gate warp,
filling inhomogeneity and energy resolution; it is not an exact likelihood.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import minimize
import cascade_hunters as ch
from cascade_hunters.forward import Grid, make_pseudo, nuisance_off

# V_cnp [V], relative lever-arm error, quadratic gate term [V],
# bias offset [meV], tip gating [meV/nu], extra Gaussian resolution [meV].
# Bounds cover the public hard profile amplitudes (2 * 1.3 times nominal).
BOUNDS = [(-1.5, 1.5), (-.09, .09), (-.15, .15), (-1.5, 1.5), (-1.5, 1.5), (0., 3.)]
PARAMETERS = ['V_cnp', 'lever_error', 'c_nl', 'dE0', 'gamma_tip', 'sigma_E']


def unit_vector(image):
    image = np.clip(image, 0, None)
    image = image / (image.mean(0, keepdims=True) + 1e-12)
    vector = (image - image.mean()).ravel()
    return vector / (np.linalg.norm(vector) + 1e-12)


def build_bank():
    index = ch.theory_index()
    energy = np.arange(-70., 70.001, 1.)
    nu = np.round(np.arange(-4., 4.001, .05), 4)
    bank = []
    for row in index:
        p = nuisance_off()
        p['r_cf'] = .15  # fixed intermediate c contribution; not tuned on dev
        pe = make_pseudo(ch.load_theory(row['name']), p, Grid(energy, 9.5 * nu),
                         max_nu_gap=.151, clip_gate=False, noise=False)
        # Setpoint is a column multiplier, removed by the scoring normalization.
        bank.append(np.asarray(pe['didv'], dtype=np.float64))
    return index, energy, nu, bank


def sample(template, energy, nu, bias, gate, params):
    cnp, lever, nonlinear, offset, tip, width = params
    b = 9.5 * (1 + lever)
    # Stable quadratic inverse, valid also in the limit nonlinear -> 0.
    filling = 2 * (gate - cnp) / (b + np.sqrt(b*b + 4*nonlinear*(gate-cnp)))
    e = bias[:, None] - offset - tip * filling[None, :]
    coordinates = np.broadcast_arrays((e-energy[0])/(energy[1]-energy[0]),
                                     (filling[None, :]-nu[0])/(nu[1]-nu[0]))
    # Additional 1.5 meV smoothing is applied equally to data and candidates.
    smooth = gaussian_filter1d(template, np.hypot(1.5, width)/(energy[1]-energy[0]), axis=0)
    return map_coordinates(smooth, coordinates, order=1, mode='nearest', prefilter=False)


def fit(pe, bank_data, real=False):
    index, energy, nu, bank = bank_data
    bias, gate, image = [np.asarray(pe[k], dtype=float) for k in ['bias', 'gate', 'didv']]
    # Fixed common observed window, including all columns for pseudo experiments.
    keep = np.abs(bias) <= 55
    if real:
        keep &= np.abs(bias) <= 40
        columns = np.abs(gate / 9.5) <= 3.5
        gate, image = gate[columns], image[:, columns]
    image = gaussian_filter1d(np.clip(image, 0, None), 1.5 / np.median(np.diff(bias)), axis=0)
    image, bias = image[keep][::2, ::2], bias[keep][::2]
    gate = gate[::2]
    x = unit_vector(image)
    # Fix nuisance search before examining dev results. Include identity and
    # deterministic space-filling starts; screen the whole physical grid.
    rng = np.random.default_rng(81471)
    bounds = BOUNDS
    starts = np.vstack([np.zeros(6), rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (8, 6))])
    candidates = []
    for i, template in enumerate(bank):
        scores = [float(x @ unit_vector(sample(template, energy, nu, bias, gate, p))) for p in starts]
        j = int(np.argmax(scores))
        candidates.append([scores[j], i, starts[j].copy()])
    # Refine only four candidates, retaining a better coarse result if necessary.
    for candidate in sorted(candidates, reverse=True, key=lambda a: a[0])[:4]:
        _, i, start = candidate
        objective = lambda p: -float(x @ unit_vector(sample(bank[i], energy, nu, bias, gate, p)))
        result = minimize(objective, start, method='Powell', bounds=bounds,
                          options={'maxfev': 140, 'xtol': .015, 'ftol': .0005})
        if -result.fun > candidate[0]:
            candidate[0], candidate[2] = -float(result.fun), result.x
    candidates.sort(reverse=True, key=lambda a: a[0])
    value, i, nuisance = candidates[0]
    return dict(cascade=index[i]['name'], **{k: index[i][k] for k in ['theta', 'eps', 'w0w1']},
                correlation=value, runner_up_gap=value-candidates[1][0],
                **dict(zip(PARAMETERS, map(float, nuisance))))
