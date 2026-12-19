"""Validate one saved public L3 summary record before fitting."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

PROFILE = {
    'schema': 'column-summaries-v1',
    'geometry': 'Titan-L3-300kV-1610mm',
    'units': {'xy_r_det': 'mm', 'beam_current_A': 'A', 'pixel_size_m': 'm', 'exposure_s': 's',
              'intensity': 'electrons'},
}
META = {'pixel_size_m', 'binning', 'exposure_s', 'beam_current_A', 'electrons'}
CHECKS = {'calibration_checked', 'single_session', 'history_checked'}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _unique(pairs):
    value = dict(pairs)
    need(len(value)==len(pairs), 'Duplicate JSON key.')
    return value


def read_json(path: Path, parse_float=float):
    need(path.is_file() and not path.is_symlink(), 'Supply a regular local JSON file.')
    with path.open('rb') as stream:
        raw = stream.read(2_000_001)
    need(len(raw)<=2_000_000, 'Summary file exceeds 2 MB.')
    return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique,parse_float=parse_float,
                      parse_constant=lambda _: need(False,'Nonfinite JSON number.'))


def example(rows):
    return dict(PROFILE, origin='analytical', instrument='manufactured',
                calibration_checked=True, single_session=True, history_checked=True,
                frames=[dict(row, quality='ok') for row in rows])


def unpack(value, schedule):
    need(type(value) is dict and set(value)==set(PROFILE)|CHECKS|{'instrument','origin','frames'},
         'Use the documented input schema without targets, predictions or extra fields.')
    need(value['origin'] in ('analytical','simulation'), 'Real instruments are unsupported for L3 inversion.')
    for key, expected in PROFILE.items():
        need(value[key]==expected, f'Unsupported {key}. See INPUTS.md.')
    need(all(value[k] is True for k in CHECKS), 'Calibration, history and session checks are required.')
    need(isinstance(value['instrument'],str) and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',value['instrument']),
         'Supply a short alphanumeric instrument pseudonym.')
    frames=value['frames']
    need(type(frames) is list and len(frames)==len(schedule)==102, 'All 102 ordered summaries are required.')
    cleaned=[]
    for i,(r,c) in enumerate(zip(frames,schedule)):
        context=f'Row {i+1}'
        need(type(r) is dict and r.get('quality')=='ok', context+' missing or flagged. Retain failed readings.')
        need(set(r)<={'control','meta','quality','pixels','intensity','x','y','r','det'}, context+' has extra fields.')
        command=r.get('control')
        need(command==c and all(type(command[k]) is type(v) for k,v in c.items()),
             context+' controls, approach, numeric types or order differ from L3.')
        m=r.get('meta')
        need(type(m) is dict and META<=set(m)<=META|{'cost','budget_used'}
             and all(finite(v) for v in m.values()), context+' requires finite metadata.')
        need(m['binning']==4 and math.isclose(m['pixel_size_m'],56e-6,rel_tol=1e-10)
             and m['exposure_s']==.00013, context+' requires binning four, 56 µm pitch and 130 µs.')
        need(m.get('cost',.5)==.5 and m.get('budget_used',(i+1)/2)==(i+1)/2, context+' inconsistent exposure ledger.')
        current=m['beam_current_A']
        need(current>0 and m['electrons']>0 and
             math.isclose(current*m['exposure_s']/1.602176634e-19,m['electrons'],rel_tol=1e-8),
             context+' current must be in amperes and agree with expected charge.')
        if i==28:
            need(math.isclose(current,1e-9,rel_tol=1e-9), 'Missing rising 1 nA normalization at slot 28.')
        n=r.get('pixels')
        need(type(n) is int and 0<=n<=1024**2 and finite(r.get('intensity')) and r['intensity']>=0,
             context+' invalid occupied-pixel count or intensity.')
        if n==0:
            need(i>=98 and r['intensity']==0 and not set(r).intersection(('x','y','r','det')),
                 context+' unsupported blank. Never impute a centroid.')
        else:
            need(r['intensity']>0 and all(finite(r.get(k)) for k in ('x','y','r'))
                 and max(abs(r['x']),abs(r['y']))<=28.672 and 0<=r['r']<=41.,
                 context+' invalid centroid or RMS. Use millimetres.')
            if not c['br'] and i<98:
                need(.985 < r['intensity']/m['electrons'] <= 1.05,
                     context+' unsupported direct-beam charge recovery.')
        if c['br']:
            v=r.get('det')
            need(type(v) is dict and {'x','y'}<=set(v)<={'x','y','satellite'} and all(finite(x) for x in v.values()) and .20<=v.get("satellite",.25)<=.30
                 and 0<math.hypot(v['x'],v['y'])<=41, context+' missing or unsupported diffraction vector in mm.')
        else:
            need('det' not in r,context+' unexpected diffraction field.')
        cleaned.append({k:v for k,v in r.items() if k!='quality'})
    return cleaned


# The baseline and updated centroid masks are distinct. Re-audit these rules
# before accepting a different source version, even if the manifest was rebuilt.
SUPPORT_SOURCES = {
    'candidate.py':'2b164cd594a85ef57aa82cf711687fbf6470e71feeeda100c332b47dd0dac8b2',
    'guarded.py':'5e572360ac25c9216b53de373a71346965e502523927dc221683ac0636b2361f',
    'legacy/level324/study_blank.py':'c92153c14135075301c495d2046cf4157ee17e32f5754d26b99a71f00ebb864e',
    'legacy/level324/gfit.py':'2334e6f9e5ce464305c7073a3e5740a5d11d85b1e4f3341212ac6a094c20b86c',
}


def check_sources(root):
    import hashlib
    for name,expected in SUPPORT_SOURCES.items():
        p=root/name
        need(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
             and hashlib.sha256(p.read_bytes()).hexdigest()==expected,
             'Unreviewed centroid selection implementation: '+name)


def masks(rows):
    """Return the four-slot masks on previously validated, ordered summaries."""
    import numpy as np
    gun=rows[-4:]
    need(len(rows)==102 and all(r['control']['d']==-1 and r['control']['a']!=0 for r in gun),
         'Expected the four terminal deflector controls.')
    visible=[i for i,r in enumerate(gun,1) if r['pixels']]
    full=[i for i in visible if gun[i-1]['intensity']/gun[i-1]['meta']['electrons']>.985]
    feature=[i for i in full if max(abs(gun[i-1]['x']),abs(gun[i-1]['y']))+2*gun[i-1]['r']<28.672]
    # Match gfit.records and NumPy complex-vector absolute value, including ties.
    m=np.array([complex(r.get('x',np.nan),r.get('y',np.nan)) for r in gun])
    distance=abs(m)
    updated=[i for i in feature if distance[i-1]>.03]
    baseline=[i for i in full if np.isfinite(m[i-1]) and .03<distance[i-1]<24.5
              and abs(gun[i-1]['control']['a'])>=.8]
    return dict(visible_gun_slots=visible,feature_gun_slots=feature,baseline_gun_slots=baseline,
                eligible_gun_slots=updated,limited=len(updated)<4,baseline_limited=len(baseline)<4)


def support(rows):
    """Require a paired comparison, without silently substituting a prior."""
    check_sources(Path(__file__).resolve().parents[1])
    selected=masks(rows)
    for name,label in [('eligible_gun_slots','optional correction'),('baseline_gun_slots','baseline')]:
        need(selected[name], f'No eligible gun centroid for {label}. Offline comparison withheld. '
             f'Visible {selected["visible_gun_slots"]}, baseline {selected["baseline_gun_slots"]}, '
             f'optional correction {selected["eligible_gun_slots"]}.')
    return dict(**selected,message='Centroid selection only. Four accepted views cannot exclude large errors.')
