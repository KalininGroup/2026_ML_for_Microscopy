"""Public nominal settings. No oracle dependency."""
import numpy as np
import json
from pathlib import Path
lenses = ['diffraction_lens', 'intermediate_lens', 'projector_lens_1', 'projector_lens_2']
level_one_coils = ['beam_deflector_lower', 'image_deflector_upper', 'image_deflector_lower']

def prior_sigma(key, nominal):
    return {'z_mm': 2.0, 'half_width_mm': 0.15 * nominal.get('half_width_mm', 1.0), 'gain': 0.05, 'gain_mT_per_unit': 0.1 * nominal.get('gain_mT_per_unit', 0.1), 'rotation_deg': 5.0}[key]

def estimate(q, mu, sd, cov):
    from fit import params
    output = {}
    for (e, k), v, s in zip(params, mu + q * sd, sd * np.sqrt(np.diag(cov))):
        output.setdefault(e, {})[k] = [v, s]
    return output
import numpy as np, json, itertools, csv
from numba import njit
from pathlib import Path
lens = ['c3_lens', 'mini_condenser', 'objective_lens', 'diffraction_lens', 'intermediate_lens', 'projector_lens_1', 'projector_lens_2']
coils = ['beam_deflector_upper', 'beam_deflector_lower', 'image_deflector_upper', 'image_deflector_lower']
nom = json.loads(Path(__file__).with_name('nominal.json').read_text())
labels = [e + '.' + k for e in lens + coils for k in (['z_mm', 'half_width_mm', 'gain'] if e in lens else ['z_mm', 'gain_mT_per_unit', 'rotation_deg'])]
mu = np.array([[nom[e][k] for k in (['z_mm', 'half_width_mm', 'gain'] if e in lens else ['z_mm', 'gain_mT_per_unit', 'rotation_deg'])] for e in lens + coils])
sd = np.array([[2, w * 0.15, 0.05] if i < 7 else [2, 0.01, 5] for i, (z, w, g) in enumerate(mu)])
