"""Check what the files store for the height calibration and estimate it from the maps -> outputs/1.13-15/calib.json.
A file is its own reference when at least 5 % of its pixels sit on the stiff plateau (large flat hard areas); otherwise it takes the mean
of the files that have one (same probe in all 7 files, same day or the next). Both scan directions are estimated; the forward one is used."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forcelib'))
from fio import *; import feat, calib
os.makedirs(OUT, exist_ok=True); est = []; MINPLATEAU = 0.05
print('stored in the files (group attributes):')
for fi, f in enumerate(files()):
    m = Map(f, 0); e = calib.estimate(m, feat); eb = calib.estimate(Map(f, 1), feat); e['backward'] = dict(a=eb['a'], phi=eb['phi'], plateau=eb['plateau'])
    e['stored_amplitude_correction'] = float(m.attrs.get('wavemode_free_wave_amplitude_correction', 'nan')); e['stored_phase_delay'] = float(m.attrs.get('wavemode_free_wave_phase_delay', 'nan'))
    e['probe'] = m.attrs.get('spm_probe_uuid'); e['k'] = m.k; e['sens'] = m.sens; e['name'] = short(f); est.append(e)
    print(' file %d %-32s amplitude_correction %s phase_delay %s | stiffest pixels: a %.3f (IQR %.3f-%.3f) phase %.2f deg (IQR %.2f..%.2f), share %.1f %%, fit rms %.2f nm | backward a %.3f phase %.2f | whole map median slope %.2f phase %.1f'
          % (fi, e['name'], e['stored_amplitude_correction'], e['stored_phase_delay'], e['a'], *e['a_iqr'], e['phi'], *e['phi_iqr'], 100 * e['plateau'], e['rms'], eb['a'], eb['phi'], e['rho_median'], e['phi_median']), flush=True)
ref = [e for e in est if e['plateau'] >= MINPLATEAU]
mean = dict(a=float(np.mean([e['a'] for e in ref])), phi=float(np.mean([e['phi'] for e in ref])))
print('files with a hard plateau: %s -> mean a %.3f (range %.3f-%.3f), mean phase %.2f deg (range %.2f..%.2f) = %.1f samples = %.2f us'
      % ([e['name'][:12] for e in ref], mean['a'], min(e['a'] for e in ref), max(e['a'] for e in ref), mean['phi'], min(e['phi'] for e in ref), max(e['phi'] for e in ref), mean['phi'] / 360 * NPTS, mean['phi'] / 360 / FREQ * 1e6))
use = [dict(a=e['a'], phi=e['phi'], own=True) if e['plateau'] >= MINPLATEAU else dict(a=mean['a'], phi=mean['phi'], own=False) for e in est]
json.dump(dict(estimates=est, mean=mean, use=use), open(OUT + '/calib.json', 'w'), indent=1)
print('wrote', OUT + '/calib.json')
