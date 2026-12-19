"""Challenge 2.4 nominal RaySim comparison and synthetic 33-parameter development checks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from mic_agent import column_submission_adapter as adapter
from mic_agent.column_instrument import PINNED_EDMORE_COMMIT, PINNED_EDMORE_FILES, _verify_pinned_files
from mic_agent.policies import column_l2_rk4 as rk

try:
    from mic_agent.public_export import _scan_content
except ImportError:
    _scan_content = None

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bench/results/2026-12-16-column-2-4-l2-rk4-parity'
FILES = [Path(rk.__file__).resolve(), Path(__file__).resolve(), ROOT / 'tests/test_column_l2_rk4.py']
VENDOR = Path.home() / '.local/share/microscopy-hackathon-3/src/vendor'
PYTHON = Path.home() / '.venvs/mic_2_4_oracle/bin/python'

# A separate interpreter loads only the public optical design and direct ray tracer.
# The input interface has no column seed or geometry overrides.
REFERENCE = """
import json, os, sys
import numpy as np
sys.path[:0] = os.environ['PYTHONPATH'].split(os.pathsep)
from emtwin.MicroscopeBuilder import build
from emtwin.RaySim import RaySim, Rays, wavelength

payload = json.load(sys.stdin)
scope = build(sys.argv[1])
sim = RaySim(scope, rtol=1e-8)
sim.solve_design(verbose=False)
fields = {k: float(scope.element(k).params['peak_field']) for k in payload['lenses']}
u = np.array(payload['disc'])
ap = scope.element('c2_aperture')
n = len(u)
rows = []
for st in payload['settings']:
    for name, field in fields.items():
        scope.element(name).params['peak_field'] = field * st['lens'].get(name, 1.)
    for name in payload['deflectors']:
        x, y = st['deflector'].get(name, [0., 0.])
        scope.element(name).params.update(field_x=-1e-4*y, field_y=1e-4*x)
    sim.refresh()
    m, ref = sim._paraxial_map(scope.source.z, ap.z)
    launch = np.linalg.solve(m[:2,2:], (u*ap.params['diameter']/2-ref[:2]).T).T
    def propagate(s, z, end):
        rays = Rays(z, s, np.full(len(s), st['ht']), np.ones(len(s)), np.zeros((len(s),2)))
        a, alive = sim.trace(rays, planes=[(end,'end')], apertures=False).at('end')
        if not alive.all():
            raise ValueError('lost reference rays')
        return a
    spec = propagate(np.column_stack((np.zeros_like(u),launch)),scope.source.z,scope.sample.z)
    kicks = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]]) if st['specimen'] else np.zeros((1,2))
    bundle = np.tile(spec,(len(kicks),1))
    bundle[:,2:] += np.repeat(kicks,n,axis=0)*wavelength(300000.+st['ht'])/2.039e-10
    cam = propagate(bundle, scope.sample.z, 1.61)[:,:2].reshape(-1,n,2)
    rows.append(dict(spec=spec.tolist(), cam=cam.tolist(),launch=launch.tolist()))
print(json.dumps(rows, allow_nan=False))
"""


def reference(settings, disc):
    if subprocess.check_output(['git', '-C', VENDOR, 'rev-parse', 'HEAD'], text=True).strip() != PINNED_EDMORE_COMMIT:
        raise RuntimeError('Unexpected EDMORE revision')
    _verify_pinned_files(VENDOR.parent, PINNED_EDMORE_FILES)
    payload = dict(settings=settings, disc=disc.tolist(), lenses=rk.ALL_LENSES, deflectors=rk.ALL_DEFLECTORS)
    env = dict(PYTHONPATH=os.pathsep.join(str(VENDOR / k) for k in ('talos-twin', 'emtwin')),
               NUMBA_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    raw = subprocess.check_output([PYTHON, '-I', '-B', '-c', REFERENCE,
                                   VENDOR / 'talos-twin/nexus/titan_3217_tem.yaml'],
                                  input=json.dumps(payload), text=True, env=env, timeout=300)
    return json.loads(raw)


def raster_moments(bundle, model):
    """Apply the same grating and weighted Bragg branches independently to each ray bundle."""
    cam = np.asarray(bundle['cam'])
    spec = np.asarray(bundle['spec'])
    keep = np.ones(len(spec), bool)
    weights = [1.]
    if len(cam) == 5:
        keep = np.all((spec[:, :2] / rk.GRATING_PERIOD_M) % 1 >= rk.GRATING_BAR_FRACTION, axis=1)
        weights = [.75] + [.0625] * 4
    size = rk.CAMERA_PX // model.binning
    image = np.zeros((size, size))
    for w, positions in zip(weights, cam):
        xy = positions[keep]
        image += w * np.histogram2d(-xy[:, 1], xy[:, 0], bins=size,
                                    range=[[-model.half_fov, model.half_fov]] * 2)[0]
    mom = rk.extract_moments(image, model.px, len(spec))
    return np.array([mom[k] for k in ('cx', 'cy', 'rho')])


def parity(model, l1, l2):
    # Two L1 blocks plus L2 single-element, mixed, and imaging probes.
    tier = l2['tier']
    fr = l2['frames']
    indices = [np.flatnonzero((tier == 2) & (fr['exc'][:, k] > 0))[0] for k in (2, 3, 4)]
    indices += [np.flatnonzero((tier == 2) & np.any(fr['defl'][:, k] != 0, axis=1))[0] for k in (1, 2)]
    indices = list(dict.fromkeys(indices))
    indices.extend(np.flatnonzero(tier == 3)[:8-len(indices)])
    indices.extend(np.flatnonzero((tier == 4) & (fr['kind'] == 1))[:2])
    frames = rk.concat_frames([rk.take_frames(l1['frames'], slice(0, 8)), rk.take_frames(fr, indices)])
    settings = rk.settings_from_frames(frames)
    i = np.arange(512) + .5
    theta = np.pi * (3 - np.sqrt(5)) * i
    disc = np.column_stack([np.cos(theta), np.sin(theta)]) * np.sqrt(i[:, None] / len(i))
    rows = []
    for k, ref in enumerate(reference(settings, disc)):
        ours = model.trace_bundle(frames, k, None, disc, bragg=settings[k]['specimen'])
        def peak(key, cols):
            return float(np.linalg.norm((ours[key] - ref[key])[..., cols], axis=-1).max())
        a, b = raster_moments(ours, model), raster_moments(ref, model)
        rows.append(dict(setting=settings[k], camera_um=1e6*peak('cam', slice(None)),
                         specimen_nm=1e9*peak('spec', slice(2)), tilt_urad=1e6*peak('spec', slice(2, 4)),
                         centroid_um=float(1e6*np.linalg.norm((a-b)[:2])), radius_um=float(1e6*abs(a[2]-b[2])),
                         reference_m=b.tolist(), rk4_m=a.tolist()))
    maxima = {key: max(r[key] for r in rows) for key in ('camera_um','specimen_nm','tilt_urad','centroid_um','radius_um')}
    return dict(settings=len(rows), rays_per_setting=len(disc), maxima=maxima, rows=rows)


def overlap(model):
    """Direct C3 effect with a fixed off-axis specimen launch, no upstream changes."""
    results = {}
    for width in (8., 11.):
        fr = rk.make_frames(2)
        fr['exc'][0, 2] = 0.
        x = np.zeros((2, 33))
        x[:, rk.L2_PARAMS.index(('c3_lens', 'half_width_mm'))] = (width-8.)/1.2
        _, phi, _, _, _, z, a, field, dz, bx, by, _ = model._pack(fr, x)
        hits = []
        for i in range(2):
            s = np.array([1e-7, -2e-7, 1e-4, 0.])
            cm = rk.ETA / np.sqrt(phi[i]*(1 + rk.EPS * phi[i]))
            if not rk._rk4_grid(s, model.grid_d, cm, z[i], a[i], field[i], 2, 9, dz[i], bx[i], by[i], 3, 5):
                raise ValueError('lost overlap ray')
            hits.append(s[:2] + s[2:] * (rk.CAMERA_Z_M-model.z_end))
        results[str(width)] = dict(end_mm=float(1e3*(z[0,2]+rk.TAIL_K*a[0,2])),
                                   camera_shift_um=float(1e6*np.linalg.norm(hits[1]-hits[0])))
    return results


def bounds(model, design, level):
    params = rk.L1_INDEX if level == 'L1' else range(33)
    frames = design['frames']
    current = model.beam_current(frames)
    records = {}
    for exposure in (.01, 5.):
        info = rk.fisher_information(model, frames, params=params, exposure_s=exposure,
                                     beam_current_a=current, extra_mask=rk.radius_mask(
                                         design['tier'], model.predict(frames)[0]))
        crb = rk.crb_from_fisher(info['fisher'], params)
        counts = np.minimum(current * exposure / rk.Q_E, rk.MAX_ELECTRONS)
        records[str(exposure)] = dict(counts=crb['counts'], ratio=dict(zip(crb['names'], crb['ratio'].tolist())),
                                      frames=info['n_frames_valid'], rows=info['n_rows'],
                                      minimum_rays=float(min(counts)), cost=rk.design_cost(design, exposure))
    return records


class SyntheticSession(rk.SyntheticL2Env):
    """Bridge from the native adapter registry to synthetic images only."""
    time_left = rk.SyntheticL2Env.time_left_s

    def _add_time(self, bucket, seconds):
        self.timings[bucket] = self.timings.get(bucket, 0.) + seconds

    def _add_report(self, values):
        self.report(**values)


def recover(seed, model, design):
    x = np.clip(np.random.default_rng(seed).standard_normal(33), -2.5, 2.5)
    env = SyntheticSession(x, seed=seed, model=rk.L2ColumnModel(fine=.6))
    token = next(adapter._TOKENS)
    adapter._SESSIONS[token] = env
    try:
        facade = adapter.PolicyFacade(token, env.first_observation)
        estimates = rk.L2RK4InversionPolicy(model=model, design=design)(facade)
    finally:
        del adapter._SESSIONS[token]
    truth = env.truth()
    prior = model.vector_to_estimates(np.zeros(33), model.sp)
    report = env.policy_report
    return dict(synthetic_seed=seed, score=rk.score_estimates(estimates, truth),
                nominal_baseline=rk.score_estimates(prior, truth), images=env.images,
                fit_valid=report['fit_valid'], s_raw_valid=report['s_raw_valid'], s_raw=report['s_raw'],
                gate=report['high_magnification_gate'], chi2_per_row=report['chi2_per_valid'])


def scan(paths):
    if _scan_content is None:
        return []
    result = {'findings': []}
    for path in paths:
        _scan_content(str(path.relative_to(ROOT)), path.read_bytes(), result)
    return result['findings']


def write_results(data):
    p = data['parity']
    m = p['maxima']
    summary = [
        '# Challenge 2.4 nominal 3D RK4 and synthetic recovery', '', rk.DISCLOSURE, '',
        f"At x = 0, {p['settings']} settings with {p['rays_per_setting']} launch rays each gave these maximum "
        'absolute differences from pinned RaySim. Vector errors use Euclidean distance.', '',
        '| Specimen (nm) | Tilt (µrad) | Camera (µm) | Raster centroid (µm) | Raster radius (µm) |',
        '|---:|---:|---:|---:|---:|',
        '| ' + ' | '.join(f'{m[k]:.8g}' for k in ('specimen_nm','tilt_urad','camera_um','centroid_um','radius_um')) + ' |',
        '', '## Prior-regularised CRB at x = 0', '',
        '| Level | Exposure (s) | Valid frames | Charged acquisitions | Minimum rays before specimen | Well / coarse / not | Organiser |',
        '|---|---:|---:|---:|---:|---|---|']
    for level, records in data['bounds'].items():
        for exposure, record in records.items():
            counts = '/'.join(map(str, record['counts'].values()))
            ref = '/'.join(map(str, rk.ORGANISER_CRB_COUNTS[level]))
            summary.append(f"| {level} | {exposure} | {record['frames']} | {record['cost']['full_acquisitions']:.5f} "
                           f"| {record['minimum_rays']:.0f} | {counts} | {ref} |")
    summary += ['', '## Synthetic development only, n = 3', '',
                '| Draw | Nominal baseline | Accuracy | Interval | Total | High magnification accepted |',
                '|---|---:|---:|---:|---:|---|']
    for r in data['recovery']:
        s = r['score']
        summary.append(f"| {r['synthetic_seed']} | {r['nominal_baseline']['total']:.6f} | {s['accuracy']:.6f} | "
                       f"{s['interval']:.6f} | {s['total']:.6f} | {r['gate']['accepted']} |")
    summary += ['', '## Posterior standard deviation divided by prior standard deviation at 0.01 s', '',
                '| Parameter | L1 | L2 |', '|---|---:|---:|']
    ratios = [data['bounds'][level]['0.01']['ratio'] for level in ('L1', 'L2')]
    for key, value in ratios[1].items():
        first = f'{ratios[0][key]:.6g}' if key in ratios[0] else 'fixed'
        summary.append(f'| {key} | {first} | {value:.6g} |')
    notes = f"""# 2026-12-16 · Challenge 2.4 verification notes

{rk.DISCLOSURE}

Run `OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=24 python scripts/verify_column_2_4_l2_parity.py`
from the project environment. Worktree base `{data['base']}` with uncommitted changes.
See `l2_rk4_parity.json` for source hashes, all settings, uncertainties and gate decisions.
EDMORE revision `{PINNED_EDMORE_COMMIT}` and pinned file hashes were checked before tracing.

## Nominal comparison and MF-7

RaySim solves the nominal YAML design. Each tracer independently solves the aperture launch block.
The matched on-axis source disc uses fixed HT per frame, no energy spread, no aperture rejection and
no camera noise. Both sets of rays use the same rasterizer at binning 8 (112 µm pixels), grating
and weighted Bragg branches. This checks propagation and paired image moments, not the full acquisition
pipeline or the accuracy of a noisy hidden-column inversion. The L1 settings are two four-frame
blocks. L2 adds individual, mixed and imaging commands.

MF-7 uses only local RK4 for a fixed off-axis specimen ray, toggling C3 excitation between 0 and 1.
At 8 mm the tail ends at 894.9 mm and the camera shift is {data['overlap']['8.0']['camera_shift_um']} µm.
At 11 mm the tail ends at 954.9 mm and the shift is {data['overlap']['11.0']['camera_shift_um']:.9g} µm.
The widened lens is synthetic. RaySim always stays at nominal geometry.

## Bounds and recovery

The local bound uses central differences of camera moments and inv(I + JᵀJ) in prior units.
Well means a ratio below 0.10, coarse below 0.50 otherwise, and not identifiable covers the rest.
Organiser reference counts use a different design and noise model (knowledge/specs/SPEC_2_4_l2_l3_design_audit.md).
The exposure comparison caps I t / q at one million rays before transmission.
Koch charges max(1, floor(t / 5 + 1e-9)) / sqrt(binning) per frame.
Direct-trace fallback at 8192 rays is outside this nominal capped-map calculation.

The public design orders probes by greedy log determinant within each tier before acquisition.
Synthetic truth uses 33 independent standard normal draws clipped to ±2.5 prior scales, with
the same draw index in a separate image RNG. The twin uses grid factor 0.6 and the fit uses 1.0.
Both share the field equations and cubic approximation. These are development checks only.
The original synthetic case 2 diagnostic implicated a 7.078 mm radius. The revised fit excludes
radii above 6 mm in tiers 3 and 4 and keeps the other valid moments. The final scores include
the change in acquisition order, so they do not isolate the radius rule's effect.
A high-magnification rejection keeps the lower-magnification solution. Uncertainties are local
Laplace estimates with residual inflation, without coverage calibration. The baseline returns
nominal parameters and prior sigmas. Zero real seeds were opened (B-1, B-4, B-8).
"""
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / name for name in ('summary.md', 'NOTES.md', 'l2_rk4_parity.json')]
    for path, content in zip(paths, ['\n'.join(summary)+'\n', notes, json.dumps(data, indent=2, allow_nan=False)+'\n']):
        path.write_text(content, encoding='utf-8')
    findings = scan(FILES + paths)
    if findings:
        raise ValueError(findings)
    if _scan_content is None:
        print('Export scan skipped (public_export unavailable)')
    else:
        print('Export findings', len(findings))


def main():
    data = dict(base=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                real_seeds=0, disclosure=rk.DISCLOSURE, edmore=PINNED_EDMORE_COMMIT,
                sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES[:2]})
    model = rk.L2ColumnModel()
    l1, l2 = rk.build_l1_design(model), rk.build_l2_design(model)
    data['overlap'] = overlap(model)
    data['parity'] = parity(model, l1, l2)
    print(data['parity']['maxima'], flush=True)
    data['bounds'] = {}
    for name, design in [('L1', l1), ('L2', l2)]:
        data['bounds'][name] = bounds(model, design, name)
        print(name, data['bounds'][name]['0.01']['counts'], flush=True)
    data['recovery'] = []
    for seed in range(3):
        row = recover(seed, model, l2)
        print(seed, row['score'], row['gate'], flush=True)
        data['recovery'].append(row)
    write_results(data)


if __name__ == '__main__':
    main()
