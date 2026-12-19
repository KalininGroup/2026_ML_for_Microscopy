"""Read-only access to aggregate evidence. Only the Python standard library is required."""
from __future__ import annotations
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'


def _read_csv(blob: bytes):
    reader = csv.DictReader(io.StringIO(blob.decode('utf-8-sig')))
    assert reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
    result = tuple(reader)
    assert result and all(None not in row and None not in row.values() for row in result)
    return result


@lru_cache(None)
def registry():
    index = (DATA / 'manifest.csv').read_bytes()
    if sha256(index).hexdigest()!='c4f384315aba4eb50ebadea430506e01cc0f8a19a2adb53eb66da22faf684028':
        raise ValueError('Aggregate manifest changed.')
    entries = _read_csv(index)
    result = {r['path']: r for r in entries}
    assert len(entries) == len(result)
    return result


@lru_cache(None)
def read(path: str):
    if not __debug__:
        raise ValueError('Enable assertions for evidence verification.')
    record = registry()[path]
    full = DATA / path
    assert not full.is_symlink() and full.resolve().is_relative_to(DATA)
    payload = full.read_bytes()
    assert sha256(payload).hexdigest() == record['sha256'], path
    if path.endswith('.csv'):
        rows = _read_csv(payload)
        assert len(rows) == int(record['rows']), path
        return rows
    assert path.endswith('.json') and not record['rows']
    return json.loads(payload)


@lru_cache(None)
def row(path: str, **selectors):
    matches = [v for v in read(path) if all(v[k] == str(value) for k, value in selectors.items())]
    if len(matches) != 1:
        raise ValueError(f'{path} {selectors} matched {len(matches)} rows')
    return matches[0]


def maps(panel, law, arm):
    """Use every paid field, including complete-map failures. Output valid and total."""
    if panel in ('phase','repeat'):
        r = row(f'{panel}/summary.csv', law=law, subset='attempted', arm=arm)
        return int(r['valid']), int(r['attempts'])
    if panel == 'display':
        r = row('display/maps.csv', law=law, map=arm)
        assert r['same_resolution'] == 'True'
        return int(r['complete']), int(r['paid_attempts'])
    raise KeyError(panel)


def phase_data():
    """Separate cohorts. The two equally numerous changing laws are pooled within each cohort."""
    out=[]
    for panel in ('phase','repeat','display'):
        for arm in ('weighted','physical3','linear','adaptive'):
            for motion, laws in (('changing',('fast','sharp')), ('stationary',('static',))):
                values = [maps(panel,g,arm) for g in laws]
                valid,total=map(sum,zip(*values))
                out.append(dict(panel=panel, population=motion, method=arm, valid=valid,
                                paid_fields=total, valid_fraction=valid/total,
                                simulated_frames=32*total))
    return out


def reporting_data():
    out=[]
    for g in ('starter','static','fast','sharp','mix'):
        for k in (4,13):
            r=row('display/sensitivity.csv',scope=f'fixed{k}',floor=48,arm='adaptive_upper',law=g)
            assert int(r['calibrated_k']) == 0 and int(r['offered_k']) == k
            out.append(dict(population=g, forced_tiles=k, eligible=int(r['eligible']),
                paid_fields=int(r['attempts']),failed=int(r['failed']),
                failure_fraction=float(r['conditional_failure']),
                one_sided_upper95=float(r['conditional_upper95']) if r['conditional_upper95'] else '',
                useful_area_fraction=float(r['useful_fraction']),
                deployed_tiles=int(r['calibrated_k'])))
    return out


def acquisition_data():
    out=[]
    for arm in ('fixed4','fixed16','starter','matched','wait','pair_compact','quadratic','projection','compact'):
        for scope in ('eight','official'):
            r=row('matched/summary.csv',scope=scope,arm=arm)
            out.append({k:r[k] for k in ('scope','arm','attempts','issued','refused','wrong','vulnerable',
                'object_frames','reference_frames','frames','frames_per_issue','covered','coverage_per_issue',
                'interval_width_rad','phase_rmse_rad_issued','gradient_rmse_rad_px_issued')})
    return out


def reference_data():
    out=[]
    for cond in ('reference','separate_peaks','origin_restored','common140'):
        a=row('reference/gauge.csv',method='amplitude',group='all',radius=64,condition=cond)
        out.append(dict(analysis=cond,aperture_bins=64,object_frames=30,reference_frames=30,
                        pooled_contrast_rad=float(a['contrast']),
                        shift_from_shared_rad=float(a['change'])))
    return out


def spatial_data():
    out=[]
    for radius in (1,2,4,8):
        a=row('reference/summary.csv',group='all',radius_px=radius)
        out.append(dict(radius_pixels=radius, pairs=int(a['pairs']),
                        recorded_frames=int(a['recorded_frames']),new_frames=int(a['new_frames']),
                        withheld=int(a['withheld']),
                        max_contrast_shift_mrad=1000*float(a['max_max_change_rad']),
                        max_derivative_change_mrad_per_pixel=1000*float(a['max_gradient_peak_rad_px'])))
    return out


def emit(rows):
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf8')


def tables():
    return dict(phase=phase_data(),reporting=reporting_data(),acquisition=acquisition_data(),
                reference=reference_data(),spatial=spatial_data())


SCALAR_DIR=BASE.parent/'evidence'/'recovery'/'aggregates'
SCALAR_SHA={
    'information.csv':'a61d2d636d5cf595e1ab149b1755275fc53610199e97965847b45bb4dce81e02',
    'summary.csv':'b894fbf76364e1dcae5b9d38e8d81496b33147333281411e4cf15831d68fdcbb',
    'decision.json':'3955bf28319d19e90ea4aa83dacc20f19f9638f34d816791aa9440d01831d569',
    'intervals.csv':'0fea2766d3305b65b1b14dd77148c52e76726b2a5bed6a8fc2f1847a6137e9ef',
    'steps.csv':'3ced2395dfa2d57b3b18a7a362e669d4944ecd29d868e235375605dba1872b67',
    'paired.csv':'c0a81f8e06c99c0a753e8369d1f00fac019f076301acfc697829a09de6b7cce9',
    'software.csv':'aa45b8b5b38510453c8410475d869c8ee92fd74f0332aa05248cfe30fb5dfafe'
}


def scalar_read(root: Path, name: str):
    path=Path(root)/name
    if not __debug__ or path.is_symlink() or not path.is_file():
        raise ValueError(f'The evidence set needs an intact {name}. Extract the full package first.')
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=SCALAR_SHA[name]:
        raise ValueError(f'Modified scalar table {name}.')
    return json.loads(raw) if name.endswith('json') else _read_csv(raw)


def plot_data(root: Path=SCALAR_DIR):
    out=tables()
    out['ambiguity']=ambiguity_data()
    out['scalar']=[]
    for s in scalar_read(root,'summary.csv'):
        if s['setting'] not in ('default','high50'):continue
        if s['method'] not in ('wait','projection48','wait48','arithmetic16','weighted16','pooled16','compact','starter'):continue
        out['scalar'].append(dict(setting=s['setting'],method=s['method'],
             issued=int(s['issued']),attempts=int(s['attempts']),wrong=int(s['wrong']),
             vulnerable=int(s['vulnerable']),frames=int(s['frames']),vulnerable_upper95=s['vulnerable_upper95']))
    out['information']=[]
    for r in scalar_read(root,'information.csv'):
        if r['setting'] not in ('default','high50'):continue
        out['information'].append(dict(setting=r['setting'],look=int(r['look']),attempts=int(r['n']),
            mean=float(r['mean']),minimum=float(r['low']),maximum=float(r['high']),
            passed48=int(r['passed48']),passed64=int(r['passed64'])))
    assert len(out['scalar'])==16 and len(out['information'])==6
    return out


def ambiguity_data():
    # Exact detector-plane construction, independent of any measured field.
    out=[]
    for x in range(128):
        q=(x-63.5)/64
        zone='right' if 80<=x<112 else ('left' if 16<=x<48 else 'outside')
        out.append(dict(column=x,region_in_rows_42_to_84=zone,q=q,
                        specimen_A_mrad=-40*q,path_A_mrad=40*q,
                        specimen_B_mrad=40*q,path_B_mrad=-40*q,combined_mrad=0.))
    return out
