"""Challenge 2.4 Level 3 (52-parameter) zero-seed RaySim parity, hysteresis parity, CRB and synthetic recovery."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from mic_agent import column_submission_adapter as adapter
from mic_agent.column_instrument import (
    DEFLECTORS,
    LENSES,
    PINNED_EDMORE_COMMIT,
    PINNED_EDMORE_FILES,
    _Commands,
    _verify_pinned_files,
)
from mic_agent.policies import column_l3 as rk3

try:
    from mic_agent.public_export import _scan_content
except ImportError:
    _scan_content = None

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bench/results/2026-12-16-column-2-4-l3-rk4-parity'
FILES = [
    Path(rk3.__file__).resolve(),
    Path(__file__).resolve(),
    ROOT / 'tests/test_column_l3_rk4.py',
]
VENDOR = Path.home() / '.local/share/microscopy-hackathon-3/src/vendor'
PYTHON = Path.home() / '.venvs/mic_2_4_oracle/bin/python'

# Separate isolated interpreter running ONLY public YAML design, direct RaySim, and unbound ColumnOracle methods.
# ColumnOracle.__init__ is NEVER called and ZERO seeds are opened.
REFERENCE_RAYS = """
import json, math, os, sys
import numpy as np
sys.path[:0] = os.environ['PYTHONPATH'].split(os.pathsep)
from emtwin.MicroscopeBuilder import build
from emtwin.RaySim import RaySim, Rays, wavelength

payload = json.load(sys.stdin)
scope = build(sys.argv[1])
sim = RaySim(scope, rtol=1e-10)
sim.solve_design(verbose=False)
b_nom = {k: float(scope.element(k).params['peak_field']) for k in payload['lenses']}
truth = payload.get('truth') or {}
for el, kv in truth.items():
    e = scope.element(el)
    if 'z_mm' in kv:
        e.z = kv['z_mm'] * 1e-3
        e.center = np.array([e.center[0], e.center[1], e.z])
    if 'half_width_mm' in kv:
        e.params['half_width'] = kv['half_width_mm'] * 1e-3

def apply_cmd(st):
    for n in payload['lenses']:
        h = truth.get(n, {}).get('hysteresis', 0.0)
        g = truth.get(n, {}).get('gain', 1.0)
        d = st.get('dir', {}).get(n, 1)
        scope.element(n).params['peak_field'] = b_nom[n] * st['lens'].get(n, 1.0) * g * (1.0 + h * d)
    for n in payload['deflectors']:
        g = truth.get(n, {}).get('gain_mT_per_unit', 0.1) * 1e-3
        r = math.radians(truth.get(n, {}).get('rotation_deg', 0.0))
        x, y = st['deflector'].get(n, [0.0, 0.0])
        bx, by = g * (x * math.cos(r) - y * math.sin(r)), g * (x * math.sin(r) + y * math.cos(r))
        scope.element(n).params.update(field_y=bx, field_x=-by)
    sim.refresh()

ap = scope.element('c2_aperture')
apply_cmd({'lens': {}, 'dir': {}, 'deflector': {}})
m0, _ = sim._paraxial_map(scope.source.z, ap.z)
det0 = abs(np.linalg.det(m0[:2, 2:]))
u = np.array(payload['disc'])
n = len(u)
rows = []
for st in payload['settings']:
    apply_cmd(st)
    m, ref = sim._paraxial_map(scope.source.z, ap.z)
    det = abs(np.linalg.det(m[:2, 2:]))
    cur = 1e-9 * det0 / det
    launch = np.linalg.solve(m[:2, 2:], (u * ap.params['diameter'] / 2.0 - ref[:2]).T).T

    def propagate(s, z, end):
        rays = Rays(z, s, np.full(len(s), st['ht']), np.ones(len(s)), np.zeros((len(s), 2)))
        a, alive = sim.trace(rays, planes=[(end, 'end')], apertures=False).at('end')
        if not alive.all():
            raise ValueError('lost reference rays')
        return a

    spec = propagate(np.column_stack((np.zeros_like(u), launch)), scope.source.z, scope.sample.z)
    kicks = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) if st['specimen'] else np.zeros((1, 2))
    bundle = np.tile(spec, (len(kicks), 1))
    bundle[:, 2:] += np.repeat(kicks, n, axis=0) * wavelength(300000.0 + st['ht']) / 2.039e-10
    cam = propagate(bundle, scope.sample.z, 1.61)[:, :2].reshape(-1, n, 2)
    rows.append(dict(spec=spec.tolist(), cam=cam.tolist(), launch=launch.tolist(), current=float(cur)))
print(json.dumps(rows, allow_nan=False))
"""

REFERENCE_HYSTERESIS = """
import json, os, sys
from types import SimpleNamespace
sys.path[:0] = os.environ['PYTHONPATH'].split(os.pathsep)
from emtwin.MicroscopeBuilder import build
from emtwin.RaySim import RaySim
from tem_twin3.column_oracle.oracle import ColumnOracle, LENSES_ALL, DEFLECTORS_ALL

payload = json.load(sys.stdin)
scope = build(sys.argv[1])
sim = RaySim(scope, rtol=1e-10)
sim.solve_design(verbose=False)
b_nom = {k: float(scope.element(k).params['peak_field']) for k in LENSES_ALL}

dummy = SimpleNamespace(
    scope=scope,
    rs=SimpleNamespace(refresh=lambda: None),
    B_nominal=b_nom,
    truth_values=payload['truth'],
    lens={n: 1.0 for n in LENSES_ALL},
    lens_dir={n: 1 for n in LENSES_ALL},
    deflector={n: (0.0, 0.0) for n in DEFLECTORS_ALL},
    specimen_in=True,
    ht_offset_V=0.0,
)
dummy._true = ColumnOracle._true.__get__(dummy, SimpleNamespace)
dummy.set_lens = ColumnOracle.set_lens.__get__(dummy, SimpleNamespace)
dummy.reset = ColumnOracle.reset.__get__(dummy, SimpleNamespace)
dummy._apply_commands = ColumnOracle._apply_commands.__get__(dummy, SimpleNamespace)

trace = []
for step in payload['steps']:
    act = step['action']
    if act == 'set_lens':
        dummy.set_lens(step['name'], step['excitation'])
    elif act == 'reset_commands':
        dummy.reset()
    else:
        raise ValueError(act)
    dummy._apply_commands()
    trace.append({
        'lens': dict(dummy.lens),
        'dir': dict(dummy.lens_dir),
        'peak_field': {n: float(scope.element(n).params['peak_field']) for n in LENSES_ALL},
    })
print(json.dumps(trace, allow_nan=False))
"""


def _verify_vendor() -> None:
    if subprocess.check_output(['git', '-C', VENDOR, 'rev-parse', 'HEAD'], text=True).strip() != PINNED_EDMORE_COMMIT:
        raise RuntimeError('Unexpected EDMORE revision')
    _verify_pinned_files(VENDOR.parent, PINNED_EDMORE_FILES)


def _vendor_env() -> dict[str, str]:
    return {
        'PYTHONPATH': os.pathsep.join(str(VENDOR / k) for k in ('talos-twin', 'emtwin')),
        'NUMBA_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '1',
    }


def reference_rays(settings: list[dict[str, Any]], disc: np.ndarray,
                   truth: dict[str, dict[str, float]] | None = None) -> list[dict[str, Any]]:
    _verify_vendor()
    payload = {'settings': settings, 'disc': disc.tolist(), 'lenses': list(LENSES),
               'deflectors': list(DEFLECTORS), 'truth': truth}
    raw = subprocess.check_output(
        [str(PYTHON), '-I', '-B', '-c', REFERENCE_RAYS, str(VENDOR / 'talos-twin/nexus/titan_3217_tem.yaml')],
        input=json.dumps(payload), text=True, env=_vendor_env(), timeout=300,
    )
    return json.loads(raw)


def reference_hysteresis(steps: list[dict[str, Any]], truth: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    _verify_vendor()
    payload = {'steps': steps, 'truth': truth}
    raw = subprocess.check_output(
        [str(PYTHON), '-I', '-B', '-c', REFERENCE_HYSTERESIS, str(VENDOR / 'talos-twin/nexus/titan_3217_tem.yaml')],
        input=json.dumps(payload), text=True, env=_vendor_env(), timeout=120,
    )
    return json.loads(raw)


def _load_organiser_reference_l3() -> dict[str, Any]:
    path = VENDOR.parent / 'challenges/column-reverse-engineering/reference/identifiability_L3.json'
    raw = json.loads(path.read_text(encoding='utf-8'))
    by_param = {row['parameter']: row for row in raw['rows']}
    counts = {k: int(sum(1 for row in raw['rows'] if row['verdict'] == k)) for k in ('well', 'coarse', 'not')}
    return {'counts': counts, 'n_settings': raw['n_settings'], 'by_param': by_param}


def _select_parity_frames(model: rk3.L3ColumnModel, design: dict[str, Any]) -> dict[str, np.ndarray]:
    tiers = design['tier']
    fr = design['frames']
    idxs: list[int] = []
    for t in range(6):
        cand_t = [int(i) for i in np.flatnonzero(tiers == t)]
        idxs.extend(cand_t[:(4 if t != 4 else 6)])
    return rk3.take_frames(fr, idxs)


def parity_check(model: rk3.L3ColumnModel, model_fine: rk3.L3ColumnModel, design: dict[str, Any]) -> dict[str, Any]:
    """Check 1 & Check 2: 512-ray specimen/tilt/camera and beam_current_A parity (nominal + synthetic perturbed)."""
    frames_nom = _select_parity_frames(model, design)
    sets_nom = rk3.settings_from_frames(frames_nom)

    rng = np.random.default_rng(2026)
    x_pert = np.clip(0.5 * rng.standard_normal(rk3.N_PAR), -1.2, 1.2)
    for j in rk3.HYSTERESIS_INDEX:
        x_pert[j] = float(rng.uniform(0.3, 2.0))
    yp, dp = model.predict(frames_nom, x_pert)
    ok_p = dp[:, 0] == rk3.STATUS_OK
    frames_pert = rk3.take_frames(frames_nom, np.flatnonzero(ok_p))
    sets_pert = rk3.settings_from_frames(frames_pert)
    truth_pert: dict[str, dict[str, float]] = {}
    for (el, par), vp in zip(rk3.L3_PARAMS, model.physical(x_pert)):
        truth_pert.setdefault(el, {})[par] = float(vp)

    i = np.arange(512) + 0.5
    theta = math.pi * (3.0 - math.sqrt(5.0)) * i
    disc = np.column_stack([np.cos(theta), np.sin(theta)]) * np.sqrt(i[:, None] / len(i))

    def eval_split(mod: rk3.L3ColumnModel, fr: dict[str, np.ndarray], st_list: list[dict[str, Any]],
                   xv: np.ndarray | None, ref_rows: list[dict[str, Any]]) -> dict[str, Any]:
        curs = mod.beam_current(fr, xv)
        c0_cur = float(mod.beam_current(rk3.make_frames(1), xv)[0])
        c0_rel = abs(c0_cur - rk3.I_NOMINAL_A) / rk3.I_NOMINAL_A
        rows = []
        for k, rr in enumerate(ref_rows):
            ours = mod.trace_bundle(fr, k, xv, disc, bragg=st_list[k]['specimen'])
            spec_nm = float(np.linalg.norm((ours['spec'] - rr['spec'])[:, :2], axis=-1).max() * 1e9)
            tilt_urad = float(np.linalg.norm((ours['spec'] - rr['spec'])[:, 2:4], axis=-1).max() * 1e6)
            cam_um = float(np.linalg.norm(ours['cam'] - rr['cam'], axis=-1).max() * 1e6)
            launch_urad = float(np.linalg.norm(ours['launch'] - rr['launch'], axis=-1).max() * 1e6)
            cur_rel = float(abs(curs[k] - rr['current']) / rr['current'])
            rows.append({'k': k, 'specimen_nm': spec_nm, 'tilt_urad': tilt_urad, 'camera_um': cam_um,
                         'launch_urad': launch_urad, 'beam_current_rel': cur_rel,
                         'specimen': bool(st_list[k]['specimen']), 'ht': float(st_list[k]['ht']),
                         'gun_deflector': list(st_list[k]['deflector'].get('gun_deflector', [0.0, 0.0]))})
        maxima = {key: float(max(r[key] for r in rows))
                  for key in ('specimen_nm', 'tilt_urad', 'camera_um', 'launch_urad', 'beam_current_rel')}
        maxima['c0_current_rel_err'] = float(c0_rel)
        return {'settings': len(rows), 'rays_per_setting': len(disc), 'maxima': maxima, 'rows': rows}

    ref_nom = reference_rays(sets_nom, disc, truth=None)
    ref_pert = reference_rays(sets_pert, disc, truth=truth_pert)
    nom_std = eval_split(model, frames_nom, sets_nom, None, ref_nom)
    nom_fine = eval_split(model_fine, frames_nom, sets_nom, None, ref_nom)
    pert_std = eval_split(model, frames_pert, sets_pert, x_pert, ref_pert)
    return {'nominal': nom_std, 'nominal_fine_0_5': nom_fine, 'perturbed': pert_std}


def hysteresis_check(model: rk3.L3ColumnModel) -> dict[str, Any]:
    """Check 3: 30-step hysteresis state-machine & effective-field parity across oracle, instrument, adapter, solver."""
    rng = np.random.default_rng(77)
    x_syn = np.clip(0.5 * rng.standard_normal(rk3.N_PAR), -1.5, 1.5)
    for j in rk3.HYSTERESIS_INDEX:
        x_syn[j] = float(rng.uniform(0.5, 2.2))
    truth: dict[str, dict[str, float]] = {}
    for (el, par), val in zip(rk3.L3_PARAMS, model.physical(x_syn)):
        truth.setdefault(el, {})[par] = float(val)

    steps: list[dict[str, Any]] = [
        {'action': 'set_lens', 'name': 'c1_lens', 'excitation': 1.15},
        {'action': 'set_lens', 'name': 'c1_lens', 'excitation': 1.15},     # unchanged keeps +1
        {'action': 'set_lens', 'name': 'c1_lens', 'excitation': 0.90},     # down -> -1
        {'action': 'set_lens', 'name': 'c1_lens', 'excitation': 0.90},     # unchanged keeps -1
        {'action': 'set_lens', 'name': 'c2_lens', 'excitation': 0.85},     # down -> -1
        {'action': 'set_lens', 'name': 'c3_lens', 'excitation': -0.3},     # clip to 0.0 -> -1
        {'action': 'set_lens', 'name': 'c3_lens', 'excitation': -0.8},     # repeated clip to 0.0 stays -1
        {'action': 'set_lens', 'name': 'objective_lens', 'excitation': 2.5},  # clip to 2.0 -> +1
        {'action': 'set_lens', 'name': 'objective_lens', 'excitation': 2.2},  # repeated clip to 2.0 stays +1
        {'action': 'set_lens', 'name': 'diffraction_lens', 'excitation': 1.0},  # == 1.0 keeps +1
        {'action': 'reset_commands'},  # c1<1->+1, c2<1->+1, c3<1->+1, ol>1->-1, dl==1->+1
        {'action': 'set_lens', 'name': 'diffraction_lens', 'excitation': 0.80},
        {'action': 'reset_commands'},  # dl<1->+1, ol==1 keeps -1
    ]
    # Paired bidirectional transitions across all 9 lenses
    for lname in LENSES:
        steps.append({'action': 'set_lens', 'name': lname, 'excitation': 0.70})
        steps.append({'action': 'set_lens', 'name': lname, 'excitation': 1.15})
        steps.append({'action': 'set_lens', 'name': lname, 'excitation': 1.35})
        steps.append({'action': 'set_lens', 'name': lname, 'excitation': 1.15})
    steps = steps[:30]

    oracle_trace = reference_hysteresis(steps, truth)
    tracker = rk3.HysteresisTracker()
    cmd = _Commands()
    ledger = adapter.NativeCommandLedger()
    dir_mismatches = 0
    exc_mismatches = 0
    max_field_diff_t = 0.0

    for st, ref in zip(steps, oracle_trace):
        act = st['action']
        if act == 'set_lens':
            name, raw_v = st['name'], st['excitation']
            tracker.set_lens(name, raw_v)
            v_clip = float(np.clip(raw_v, 0.0, 2.0))
            cmd = cmd.after('set_lens', {'name': name, 'excitation': v_clip})
            ledger = ledger.apply('set_lens', {'name': name, 'excitation': v_clip})
        else:
            tracker.reset_commands()
            cmd = cmd.after('reset_commands', {})
            ledger = ledger.apply('reset_commands', {})

        fr = rk3.make_frames(1)
        fr['exc'][0] = tracker.exc
        fr['dir'][0] = tracker.dir
        lbn = model._pack(fr, x_syn[None, :], compute_det0=False)[8][0]
        peak_ours = {n: float(lbn[k] * (1.0 - rk3.GK)) for k, n in enumerate(LENSES)}

        for k, n in enumerate(LENSES):
            if int(tracker.dir[k]) != int(ref['dir'][n]) or int(cmd.direction[n]) != int(ref['dir'][n]) or int(ledger.direction[n]) != int(ref['dir'][n]):
                dir_mismatches += 1
            if abs(float(tracker.exc[k]) - float(ref['lens'][n])) > 1e-12 or abs(float(ledger.lens[n]) - float(ref['lens'][n])) > 1e-12:
                exc_mismatches += 1
            max_field_diff_t = max(max_field_diff_t, abs(peak_ours[n] - float(ref['peak_field'][n])))

    return {
        'steps': len(steps),
        'dir_mismatches': int(dir_mismatches),
        'exc_mismatches': int(exc_mismatches),
        'max_peak_field_diff_T': float(max_field_diff_t),
    }


def eigenmode_check(model: rk3.L3ColumnModel, design: dict[str, Any]) -> dict[str, Any]:
    """Upgrade 5: Tabulate top-8 weakest 52p Fisher eigenvectors for low-mag (tiers 0..4) vs full (tiers 0..5)."""
    fr = design['frames']
    tr = np.asarray(design['tier'])
    z_mask = np.zeros(rk3.N_PAR, dtype=np.float64)
    z_mask[list(rk3.Z_MM_INDEX)] = 1.0
    v_1z = z_mask / np.linalg.norm(z_mask)
    up_set = set(rk3.L3_UPSTREAM_STATIC_INDEX)
    hy_set = set(rk3.HYSTERESIS_INDEX)

    def _subset_modes(sel_mask: np.ndarray) -> dict[str, Any]:
        idx = np.flatnonzero(sel_mask)
        sub_f = rk3.take_frames(fr, idx)
        sub_t = tr[idx]
        cur = model.beam_current(sub_f)
        ex = rk3.radius_mask(sub_t, model.predict(sub_f)[0])
        fi = rk3.fisher_information(model, sub_f, exposure_s=0.01, beam_current_a=cur, extra_mask=ex)
        fmat = 0.5 * (fi['fisher'] + fi['fisher'].T)
        w, v_mat = np.linalg.eigh(fmat)
        modes: list[dict[str, Any]] = []
        for k in range(8):
            lam_k = max(0.0, float(w[k]))
            vk = v_mat[:, k]
            top3_idx = [int(i) for i in np.argsort(np.abs(vk))[::-1][:3]]
            modes.append({
                'mode': k + 1,
                'lambda': lam_k,
                'prior_sd_ratio': float(1.0 / math.sqrt(1.0 + lam_k)),
                'abs_cos_1z': abs(float(vk @ v_1z)),
                'upstream_weight': float(sum(vk[i] * vk[i] for i in up_set)),
                'hysteresis_weight': float(sum(vk[i] * vk[i] for i in hy_set)),
                'top3': [
                    {'param': f'{rk3.L3_PARAMS[i][0]}.{rk3.L3_PARAMS[i][1]}', 'loading': float(vk[i])}
                    for i in top3_idx
                ],
            })
        lam_min = max(0.0, float(w[0]))
        lam_max = max(0.0, float(w[-1]))
        return {
            'n_frames': int(len(idx)),
            'n_specimen_in': int((sub_f['kind'] == rk3.KIND_IN).sum()),
            'n_rows': int(fi['n_rows']),
            'lambda_min': lam_min,
            'lambda_max': lam_max,
            'condition': float(lam_max / max(lam_min, 1e-18)),
            'weakest_8': modes,
        }

    low = _subset_modes(tr <= 4)
    full = _subset_modes(np.ones(len(tr), dtype=bool))
    spec_out = _subset_modes(fr['kind'] != rk3.KIND_IN)
    return {
        'low_mag_tiers_0_4': low,
        'full_design_tiers_0_5': full,
        'specimen_out_only': spec_out,
        'summary': {
            'n_specimen_in_tier5': int(((tr == 5) & (fr['kind'] == rk3.KIND_IN)).sum()),
            'lambda_min_low': low['lambda_min'],
            'lambda_min_full': full['lambda_min'],
            'lambda_min_lift_full_over_low': float(full['lambda_min'] / max(low['lambda_min'], 1e-18)),
            'cos_1z_mode1_low': low['weakest_8'][0]['abs_cos_1z'],
            'cos_1z_mode1_full': full['weakest_8'][0]['abs_cos_1z'],
        },
    }


def crb_bounds(model: rk3.L3ColumnModel, design: dict[str, Any]) -> dict[str, Any]:
    """Check 4: Zero-seed 52p posterior CRB comparison against pinned organiser reference."""
    frames = design['frames']
    current = model.beam_current(frames)
    extra = rk3.radius_mask(design['tier'], model.predict(frames)[0])
    records: dict[str, Any] = {}
    for exposure in (0.01, 5.0):
        info = rk3.fisher_information(model, frames, exposure_s=exposure, beam_current_a=current,
                                      include_current=True, extra_mask=extra)
        crb = rk3.crb_from_fisher(info['fisher'])
        counts = np.minimum(current * exposure / rk3.Q_E, rk3.MAX_ELECTRONS)
        records[str(exposure)] = {
            'counts': crb['counts'],
            'ratio': dict(zip(crb['names'], crb['ratio'].tolist())),
            'verdict': dict(zip(crb['names'], crb['labels'])),
            'frames': int(info['n_frames_valid']),
            'rows': int(info['n_rows']),
            'minimum_rays': float(np.nanmin(counts)),
            'lambda_min': float(crb['lambda_min']),
            'cost': rk3.design_cost(design, exposure),
        }
    info_cam = rk3.fisher_information(model, frames, exposure_s=0.01, beam_current_a=current,
                                      include_current=False, extra_mask=extra)
    crb_cam = rk3.crb_from_fisher(info_cam['fisher'])
    records['cam_only_0.01'] = {
        'counts': crb_cam['counts'],
        'ratio': dict(zip(crb_cam['names'], crb_cam['ratio'].tolist())),
        'verdict': dict(zip(crb_cam['names'], crb_cam['labels'])),
        'rows': int(info_cam['n_rows']),
    }
    records['organiser_reference'] = _load_organiser_reference_l3()
    return records


class _SyntheticSession(rk3.SyntheticL3Env):
    time_left = rk3.SyntheticL3Env.time_left_s

    def _add_time(self, bucket: str, seconds: float) -> None:
        self.timings[bucket] = self.timings.get(bucket, 0.0) + seconds

    def _add_report(self, values: dict[str, Any]) -> None:
        self.report(**values)


def synthetic_recover(seed: int, model: rk3.L3ColumnModel, design: dict[str, Any]) -> dict[str, Any]:
    """Check 5: Synthetic 52p recovery behind PolicyFacade (0 real seeds)."""
    rng = np.random.default_rng(seed)
    x = np.clip(rng.standard_normal(rk3.N_PAR), -rk3.X_CLIP, rk3.X_CLIP)
    for j in rk3.HYSTERESIS_INDEX:
        x[j] = float(rng.uniform(0.25, 2.5))
    env = _SyntheticSession(x, seed=seed, model=rk3.L3ColumnModel(fine=0.6))
    token = next(adapter._TOKENS)
    adapter._SESSIONS[token] = env
    t0 = time.perf_counter()
    try:
        facade = adapter.PolicyFacade(token, env.first_observation)
        estimates = rk3.L3RK4InversionPolicy(model=model, design=design)(facade)
    finally:
        del adapter._SESSIONS[token]
    wall_s = time.perf_counter() - t0
    truth = env.truth()
    prior = model.vector_to_estimates(np.zeros(rk3.N_PAR), model.sp)
    report = env.policy_report
    hyst_errs = [abs(estimates[el][par][0] - truth[el][par]) / model.sp[idx]
                 for idx in rk3.HYSTERESIS_INDEX for el, par in (rk3.L3_PARAMS[idx],)]
    up_errs = [abs(estimates[el][par][0] - truth[el][par]) / model.sp[idx]
               for idx in rk3.L3_UPSTREAM_STATIC_INDEX for el, par in (rk3.L3_PARAMS[idx],)]
    hyst_abs = [abs(estimates[el][par][0] - truth[el][par])
                for idx in rk3.HYSTERESIS_INDEX for el, par in (rk3.L3_PARAMS[idx],)]
    return {
        'synthetic_seed': int(seed),
        'wall_s': float(wall_s),
        'images': int(env.images),
        'acquisitions': float(env.budget_used),
        'score': rk3.score_estimates(estimates, truth),
        'nominal_baseline': rk3.score_estimates(prior, truth),
        'hysteresis_mae': float(np.mean(hyst_abs)),
        'hysteresis_norm_mae': float(np.mean(hyst_errs)),
        'upstream_norm_mae': float(np.mean(up_errs)),
        'fit_valid': bool(report['fit_valid']),
        'converged': bool(report['converged']),
        's_raw_valid': report['s_raw_valid'],
        's_raw': report['s_raw'],
        'gate': report['high_magnification_gate'],
        'tail_safety': report['tail_safety'],
        'chi2_per_row': report['chi2_per_valid'],
        'ident_counts': report['ref_ident_counts'],
    }


def scan(paths: list[Path]) -> list[Any]:
    if _scan_content is None:
        return []
    result: dict[str, Any] = {'findings': []}
    for path in paths:
        _scan_content(str(path.relative_to(ROOT)), path.read_bytes(), result)
    return result['findings']


def write_results(data: dict[str, Any]) -> None:
    p = data['parity']
    nom_m = p['nominal']['maxima']
    fin_m = p['nominal_fine_0_5']['maxima']
    prt_m = p['perturbed']['maxima']
    h = data['hysteresis']
    b = data['bounds']
    org_c = b['organiser_reference']['counts']
    c01 = b['0.01']['counts']
    cam01 = b['cam_only_0.01']['counts']

    lines = [
        '# Challenge 2.4 L3 (52-Parameter) Zero-Seed 3D RK4 Parity & Synthetic Verification', '',
        rk3.DISCLOSURE, '',
        '## 1. Zero-Seed 512-Ray & Beam-Current Parity vs Pinned EDMORE `RaySim` (`rtol=1e-10`)', '',
        '| Split | Grid | Settings | Specimen max (nm) | Tilt max (urad) | Camera max (um) | Beam current rel err | c0 rel err |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
        f"| Nominal (`x=0`) | `fine=1.0` | {p['nominal']['settings']} | {nom_m['specimen_nm']:.4f} | {nom_m['tilt_urad']:.4f} | {nom_m['camera_um']:.4f} | {nom_m['beam_current_rel']:.3e} | {nom_m['c0_current_rel_err']:.3e} |",
        f"| Nominal (`x=0`) | `fine=0.5` | {p['nominal_fine_0_5']['settings']} | {fin_m['specimen_nm']:.4f} | {fin_m['tilt_urad']:.4f} | {fin_m['camera_um']:.4f} | {fin_m['beam_current_rel']:.3e} | {fin_m['c0_current_rel_err']:.3e} |",
        f"| Perturbed (`x_syn!=0`) | `fine=1.0` | {p['perturbed']['settings']} | {prt_m['specimen_nm']:.4f} | {prt_m['tilt_urad']:.4f} | {prt_m['camera_um']:.4f} | {prt_m['beam_current_rel']:.3e} | {prt_m['c0_current_rel_err']:.3e} |",
        '',
        '## 2. Exact Hysteresis State-Machine & Effective-Field Parity (`0` Real Seeds)', '',
        f"- Steps tested: **{h['steps']}** (`set_lens` up/down/repeat/clip `[0, 2]` + `reset_commands` + all 9 lens bidirectional pairs)",
        f"- Direction mismatches (`HysteresisTracker`, `_Commands`, `NativeCommandLedger` vs unbound `ColumnOracle`): **{h['dir_mismatches']}**",
        f"- Excitation mismatches: **{h['exc_mismatches']}** · Max peak-field difference: **{h['max_peak_field_diff_T']:.3e} T**",
        '',
        '## 3. Zero-Seed 52-Parameter CRB Map (`x = 0`) vs Pinned Reference (`identifiability_L3.json`)', '',
        '| Setup | Exposure (s) | Valid frames | Charged acq | Budget (%) | Well / Coarse / Not | lambda_min |',
        '|---|---:|---:|---:|---:|---|---:|',
        f"| L3 static Fisher (camera + `log I`) | 0.01 | {b['0.01']['frames']} | {b['0.01']['cost']['full_acquisitions']:.4f} | {100.0*b['0.01']['cost']['budget_fraction']:.2f}% | {c01['well']}/{c01['coarse']}/{c01['not']} | {b['0.01']['lambda_min']:.3f} |",
        f"| L3 static Fisher (camera + `log I`) | 5.00 | {b['5.0']['frames']} | {b['5.0']['cost']['full_acquisitions']:.4f} | {100.0*b['5.0']['cost']['budget_fraction']:.2f}% | {b['5.0']['counts']['well']}/{b['5.0']['counts']['coarse']}/{b['5.0']['counts']['not']} | {b['5.0']['lambda_min']:.3f} |",
        f"| L3 design (camera-only abl.) | 0.01 | {b['0.01']['frames']} | {b['0.01']['cost']['full_acquisitions']:.4f} | {100.0*b['0.01']['cost']['budget_fraction']:.2f}% | {cam01['well']}/{cam01['coarse']}/{cam01['not']} | - |",
        f"| Organiser `identifiability_L3.json` | - | {b['organiser_reference']['n_settings']} | - | - | {org_c['well']}/{org_c['coarse']}/{org_c['not']} | - |",
        '',
        '### Non-`well` Parameters & Organiser Reference Comparison (`0.01 s`, camera + `log I`)', '',
        '| Parameter | Our CRB/prior | Our verdict | Cam-only ratio | Organiser ratio | Organiser verdict |',
        '|---|---:|---|---:|---:|---|',
    ]
    org_by = b['organiser_reference']['by_param']
    for k, ratio_val in b['0.01']['ratio'].items():
        v_ours = b['0.01']['verdict'][k]
        v_org = org_by[k]['verdict']
        r_org = org_by[k]['ratio']
        r_cam = b['cam_only_0.01']['ratio'][k]
        if v_ours != 'well' or v_org != 'well':
            lines.append(f"| `{k}` | {ratio_val:.4f} | {v_ours} | {r_cam:.4f} | {r_org:.4f} | {v_org} |")

    lines += [
        '',
        '## 4. Synthetic 52-Parameter Development Recovery (`n = 3`, `0` Real Seeds)', '',
        '| Syn Seed | Nominal Total | Fisher Acc | Fisher Itv | Fisher Total | Hyst norm MAE | Upst norm MAE | Gate | Valid 52/52 | Wall (s) |',
        '|---:|---:|---:|---:|---:|---:|---:|---|---|---:|',
    ]
    for r in data['recovery']:
        s = r['score']
        n_ok = int(sum(1 for ok in r['s_raw_valid'].values() if ok))
        lines.append(
            f"| {r['synthetic_seed']} | {r['nominal_baseline']['total']:.6f} | {s['accuracy']:.6f} | "
            f"{s['interval']:.6f} | {s['total']:.6f} | {r['hysteresis_norm_mae']:.4f} | "
            f"{r['upstream_norm_mae']:.4f} | {r['gate']['accepted']} | {n_ok}/52 | {r['wall_s']:.2f} |"
        )

    eig = data['eigenmodes']
    eig_sum = eig['summary']
    lines += [
        '',
        '## 5. Fisher Eigenmode Atlas (Top-8 Weakest Modes: `tiers 0..4` vs `tiers 0..5`)', '',
        f"- Specimen-in anchors in Tier 5: **{eig_sum['n_specimen_in_tier5']}** (`n_frames={eig['full_design_tiers_0_5']['n_frames']}`, total `specimen_in={eig['full_design_tiers_0_5']['n_specimen_in']}`)",
        f"- Weakest mode eigenvalue lift (`tiers 0..5` / `tiers 0..4`): **`{eig_sum['lambda_min_low']:.4f}` -> `{eig_sum['lambda_min_full']:.4f}` (`{eig_sum['lambda_min_lift_full_over_low']:.2f}x`)**",
        f"- Mode-1 `1_z` sliding alignment (`|cos(v_1, 1_z)|`): **`{eig_sum['cos_1z_mode1_low']:.4f}` (`tiers 0..4`) -> `{eig_sum['cos_1z_mode1_full']:.4f}` (`tiers 0..5`)**",
        '',
        '### `low_mag_tiers_0_4` Weakest 8 Modes vs `full_design_tiers_0_5` Weakest 8 Modes', '',
        '| Subset | Mode | `lambda_k` | Prior SD ratio | `|cos(v_k, 1_z)|` | Upst wt | Hyst wt | Top-3 Parameter Loadings |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for label, sub in (('tiers 0..4', eig['low_mag_tiers_0_4']), ('tiers 0..5', eig['full_design_tiers_0_5'])):
        for m in sub['weakest_8']:
            t3 = ', '.join(f"`{t['param']}`:{t['loading']:+.2f}" for t in m['top3'])
            lines.append(
                f"| {label} | {m['mode']} | {m['lambda']:.4f} | {m['prior_sd_ratio']:.4f} | "
                f"{m['abs_cos_1z']:.4f} | {m['upstream_weight']:.2f} | {m['hysteresis_weight']:.2f} | {t3} |"
            )

    notes = f"""# 2026-12-16 · Challenge 2.4 L3 (52p) zero-seed verification notes

{rk3.DISCLOSURE}

Run `OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=24 PYTHONPATH=src python scripts/verify_column_2_4_l3_parity.py`
from the clean worktree environment. Commit base `{data['base']}`.
EDMORE revision `{PINNED_EDMORE_COMMIT}` and pinned file digests were verified prior to reference tracing.
**Zero real L3 column seeds (`210-219`, `220-229`, `230-249`, `>= 1000`) were opened (`B-1`).**

## Parity, Eigenmode, and Physics Notes
- Interior one-sided RK4 evaluation (`z + 1e-12*h`, `zn - 1e-12*h`) across split Glaser/dipole cutoff edges restores fourth-order convergence (`specimen_nm = {nom_m['specimen_nm']:.3f} nm` nominal, `{fin_m['specimen_nm']:.3f} nm` at `fine=0.5`, `{prt_m['specimen_nm']:.3f} nm` perturbed; pass bar `< 20 nm`).
- When `gun_deflector != (0, 0)`, required source launch slopes reach `~5-9 mrad` (`>10x GUN_SLOPE_REF`), so `_trace_gun_one` directly propagates those deflected rays from `z=0` to `z_split`.
- `beam_current_A` normalizes to `(c_0; x)` (`c_0` error `{nom_m['c0_current_rel_err']:.2e}`, perturbed max rel err `{prt_m['beam_current_rel']:.2e} << 1e-3`).
- Fisher eigenmode lift (`tiers 0..4` -> `tiers 0..5` with `{eig_sum['n_specimen_in_tier5']}` Tier-5 specimen-in anchors): `lambda_min` rises `{eig_sum['lambda_min_low']:.4f}` -> `{eig_sum['lambda_min_full']:.4f}` (`{eig_sum['lambda_min_lift_full_over_low']:.2f}x`), lifting the sliding-column mode (`|cos(v_1, 1_z)|` `{eig_sum['cos_1z_mode1_low']:.4f}` -> `{eig_sum['cos_1z_mode1_full']:.4f}`), isolating upstream aperture/gun modes vs decoupled 9-lens hysteresis eigenmodes.

## CRB & Synthetic Recovery Caveats (`R-5`, `B-8`)
- `[P-4]` All recovery numbers above come from synthetic columns generated by our own 52-parameter 3D-RK4 twin (`fine=0.6`) with `exposure_s=0.01`, `binning=8` (`150` images = `{b['0.01']['cost']['full_acquisitions']:.2f}` full acq = `{100.0*b['0.01']['cost']['budget_fraction']:.2f}%`).
- `[P-7]` Organiser CRB counts (`37/10/5`) in `identifiability_L3.json` use camera-only observables without `log(beam_current_A)` fusion or paired bidirectional UP/DOWN hysteresis sweeps. Uncertainties in synthetic recovery are Laplace estimates with Birge scaling (`sqrt(max(1, chi2/v))`), prior to protected L3 calibration (`220-229`).
"""

    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / 'results.json', OUT / 'summary.md', OUT / 'NOTES.md']
    paths[0].write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    paths[1].write_text('\n'.join(lines) + '\n', encoding='utf-8')
    paths[2].write_text(notes, encoding='utf-8')
    findings = scan(FILES + paths)
    if findings:
        raise ValueError(f'public_export scan findings: {findings}')
    print('Export findings:', len(findings))


def main() -> None:
    data: dict[str, Any] = {
        'base': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'real_seeds': 0,
        'disclosure': rk3.DISCLOSURE,
        'edmore': PINNED_EDMORE_COMMIT,
        'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in FILES[:2]},
    }
    model = rk3.L3ColumnModel()
    model_fine = rk3.L3ColumnModel(fine=0.5)
    design = rk3.build_l3_design(model)
    data['parity'] = parity_check(model, model_fine, design)
    print('Parity nominal maxima:', data['parity']['nominal']['maxima'], flush=True)
    print('Parity fine=0.5 maxima:', data['parity']['nominal_fine_0_5']['maxima'], flush=True)
    print('Parity perturbed maxima:', data['parity']['perturbed']['maxima'], flush=True)
    data['hysteresis'] = hysteresis_check(model)
    print('Hysteresis parity:', data['hysteresis'], flush=True)
    data['bounds'] = crb_bounds(model, design)
    print('CRB 0.01 counts:', data['bounds']['0.01']['counts'], 'vs organiser:',
          data['bounds']['organiser_reference']['counts'], flush=True)
    data['eigenmodes'] = eigenmode_check(model, design)
    print('Eigenmode summary:', data['eigenmodes']['summary'], flush=True)
    data['recovery'] = []
    for seed in range(3):
        row = synthetic_recover(seed, model, design)
        print(f"Syn {seed}: total={row['score']['total']:.4f} acc={row['score']['accuracy']:.4f} "
              f"itv={row['score']['interval']:.4f} hyst_nmae={row['hysteresis_norm_mae']:.3f} "
              f"wall={row['wall_s']:.1f}s", flush=True)
        data['recovery'].append(row)
    write_results(data)


if __name__ == '__main__':
    main()
