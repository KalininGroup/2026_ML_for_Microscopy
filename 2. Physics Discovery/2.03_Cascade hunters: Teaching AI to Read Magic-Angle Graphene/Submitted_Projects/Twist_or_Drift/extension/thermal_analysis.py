"""Reproducible spectral and measurement contrasts from THERMAL.md.

Use only retained states with an independent CPU calculation at each
converged self-energy. The original data and locked estimates stay separate.
All QMC spectra are total local spectral weight. Their material parameters
are conditional. These comparisons do not infer experimental fillings.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from analyze_real import (Library, add_grid, decision, dump, eligibility, load_panel,
                          load_run_npz, PANELS, select_panel)
from cascade_hunters.io import data_dir

SPECS = {'main': (1.5, 40.), 'raw': (0., 40.), 'wide': (1.5, 75.),
         'raw_wide': (0., 75.)}
TEMPS = (6., 11.6, 23.2, 46.4)


def table(name, filename, w):
    """Sort BOTH coordinates along with the data, verify a full product and regrid energy."""
    path = data_dir() / 'theory/qmc' / name / filename
    x, e, y = np.loadtxt(path).T
    a, b = np.unique(x), np.unique(e)
    assert np.isfinite(y).all() and y.min() >= 0
    assert len(x) == len(a) * len(b) and w.min() >= b[0] and w.max() <= b[-1]
    order = np.lexsort((e, x))
    np.testing.assert_array_equal(x[order], np.repeat(a, len(b)))
    np.testing.assert_array_equal(e[order], np.tile(b, len(a)))
    Y = y[order].reshape(len(a), len(b))
    result = np.stack([np.interp(w, b, row) for row in Y])
    return a, result, dict(rows=len(a), energies=len(b), reordered=int((order != np.arange(len(order))).sum() // len(b)))


def normalized(A, w, sigma=1.5, window=40.):
    """Area normalization on a uniform grid. Use the same energy points in both spectra."""
    assert A.shape[-1] == len(w)
    assert np.isfinite(A).all() and A.min() >= -1.e-10
    np.testing.assert_allclose(np.diff(w), w[1]-w[0], atol=1e-10)
    Z = np.maximum(A, 0)
    if sigma:
        Z = gaussian_filter1d(Z, sigma / (w[1]-w[0]), axis=-1)
    Z = Z[..., np.abs(w) <= window + 1.e-9]
    mass = Z.sum(-1, keepdims=True)
    assert np.all(mass > 0)
    return Z / mass


def tv(A, B):
    z = np.abs(A-B).sum(-1)*.5
    assert z.min() >= 0 and z.max() <= 1+1.e-12
    return z


def stats(z):
    z = np.asarray(z, dtype=float)
    return dict(n=int(z.size), mean=float(z.mean()), median=float(np.median(z)), maximum=float(np.max(z)))


def ticks(it):
    v = np.rint(it['nu'] * 10).astype(int)
    np.testing.assert_allclose(v / 10., it['nu'], atol=1.e-6)
    assert np.all(np.diff(v)>0)
    return v


def support(items, limit=35):
    common = set.intersection(*(set(ticks(it)) for it in items))
    return np.array(sorted(row for row in common if 0 <= row <= limit), dtype=int)


def spectrum(it, rows, ratio=1.):
    vv = ticks(it)
    ids = np.searchsorted(vv, rows)
    np.testing.assert_array_equal(vv[ids], rows)
    return it['Af'][ids] + ratio * it['Ac'][ids]


def compare(A, B, w, rows=None):
    if rows is None:
        rows = support([A, B])
    assert len(rows) > 0
    out = {'fillings': (rows/10.).tolist()}
    for key, ratio in [('projected', .15), ('total', 1.)]:
        out[key] = {}
        for tag, params in SPECS.items():
            first, second = [normalized(spectrum(it, rows, ratio), w, *params) for it in (A, B)]
            delta = tv(first, second)
            out[key][tag] = dict(**stats(delta), max_at=float(rows[delta.argmax()]/10.), by_row=delta.tolist())
    return out


def add_checked(lib, folder):
    report = json.loads((folder/'finished.json').read_text())
    rejected = add_grid(lib, folder, 'gpu')
    if rejected:
        return None, dict(rejected, T=report['T'])
    item = lib.items[-1]
    meta = dict(name=item['name'], theta=item['theta'], eps=item['eps'], w0w1=item['w0w1'],
                T=report['T'], **eligibility(item))
    return item, meta


def references(a):
    lib = Library(names=[])
    w = lib.w
    ref = {}
    catalogue = {}
    for folder in sorted(a.reference.glob('*/finished.json')):
        it, info = add_checked(lib, folder.parent)
        T = info['T']
        assert T not in ref and (info['theta'], info['eps'], info['w0w1']) == (1.05, 6., .8)
        catalogue[T] = info
        ref[T] = it
    assert sorted(ref) == list(TEMPS) and all(catalogue[T]['eligible'] for T in (6., 11.6))
    nu, energy, f, c = load_run_npz(a.cpu105)
    lib.add('cpu105', nu, energy, f, c, kind='cpu', theta=1.05, eps=6., w0w1=.8)
    cpu = lib.items[-1]
    comparison = compare(cpu, ref[11.6], w)
    comparison['different_support'] = [int(x)/10 for x in sorted(set(ticks(cpu)) ^ set(ticks(ref[11.6]))) if x>=0]
    print('GPU vs independent CPU',len(comparison['fillings']),comparison['projected']['main']['mean'],
          comparison['projected']['main']['maximum'], flush=True)
    rows = support([ref[11.6],ref[46.4]])
    row_all = support(list(ref.values()))
    qmc, sources = {}, {}
    for T, name, filename in [(11.6, 'cascade_plot_2', 'aw_tot.dat'), (46.4, 'cascade_plot_6', 'Aw_tot.dat')]:
        occ, Y, sources[name] = table(name, filename, w)
        qmc[T] = interp1d(occ-12., Y, axis=0, bounds_error=True)
    tests = {}
    for label, group, ix in [('main', (11.6, 46.4), rows), ('all_T', TEMPS, row_all)]:
        comparisons = {}
        for tag, params in SPECS.items():
            ref_q = {T: normalized(fn(ix/10.), w, *params) for T, fn in qmc.items()}
            ipt = {T: normalized(spectrum(ref[T], ix), w, *params) for T in group}
            comp = {}
            for tq in qmc:
                summary = {}
                for ti in group:
                    dist = tv(ref_q[tq], ipt[ti])
                    summary[str(ti)] = dict(**stats(dist), by_row=dist.tolist())
                comp[str(tq)] = summary
            matched = tv(ref_q[11.6],ipt[11.6])+tv(ref_q[46.4],ipt[46.4])
            cross = tv(ref_q[11.6],ipt[46.4])+tv(ref_q[46.4],ipt[11.6])
            d = (cross-matched)/2
            # Descriptive thermal contrasts. A single QMC calculation is not an ensemble.
            comparisons[tag] = dict(qmc_to_ipt=comp, matched_mean=float(matched.mean()/2),
                cross_mean=float(cross.mean()/2), matched_gain=float(d.mean()),
                matched_wins=int((d>0).sum()), qmc_change=stats(tv(*ref_q.values())),
                ipt_change=stats(tv(ipt[11.6],ipt[46.4])))
            if label == 'main':
                print('matched',tag, len(ix), round(matched.mean()/2,6),
                      'cross',round(cross.mean()/2,6),'wins',int((d>0).sum()),flush=True)
        tests[label] = dict(filling=(ix/10.).tolist(), comparisons=comparisons)
    local = []
    for i, filling in enumerate((-2., -1.5, 0.), start=1):
        name='temperature_plot_'+str(i)
        temp, Z, sources[name] = table(name, 'aw_%.1f.dat' % (12.+filling), w)
        for T in TEMPS:
            row = int(round(10*filling))
            if T<temp.min() or T>temp.max():
                local.append(dict(nu=filling, T=T, missing='outside QMC temperature support'))
                continue
            if row not in ticks(ref[T]):
                local.append(dict(nu=filling, T=T, missing='IPT state unavailable'))
                continue
            q = interp1d(temp,Z,axis=0,bounds_error=True)(T)
            A = spectrum(ref[T],np.array([row]))[0]
            rr = np.where(np.isclose(temp, T, atol=1e-10,rtol=0))[0]
            bracket = [T] if len(rr) else temp[np.searchsorted(temp,T)+np.array([-1,0])].tolist()
            record = dict(nu=filling, T=T, bracket=bracket)
            for tag, params in SPECS.items():
                record[tag] = float(tv(normalized(q,w,*params),normalized(A,w,*params)))
            if T in qmc:
                record['internal_qmc_map_to_local_tv'] = float(tv(normalized(q,w),normalized(qmc[T](filling),w)))
            local.append(record)
    result = dict(note='TV of normalized total spectra, except explicit projected f + 0.15 c comparisons. '
                  'QMC coordinates sorted with spectra. No QMC temperature extrapolation. '
                  'The assumed nominal material parameters are conditional.', catalogue=catalogue,
                  cpu_comparison=comparison, sources=sources, contrasts=tests, fixed_filling=local)
    dump(a.out/'thermal_reference.json', result)


def material(it):
    return round(it['theta']*100), round(it['eps']), round(it['w0w1']*10)


def slug(trio):
    return 'th%03d_e%02d_r%d' % trio


def thermal_folder(parent, trio, t):
    return parent / (slug(trio) + '_T%03d' % round(t*10))


def restriction(lib, it, ix, label):
    # Rebuild negative rows rather than copying the positive rows twice.
    f = spectrum(it, ix, 0)
    c = it['Ac'][np.searchsorted(ticks(it), ix)]
    j = lib.add(label+'_'+it['name'], ix/10., lib.w, f, c, kind=label,
                **{k:it[k] for k in ('theta','eps','w0w1')})
    return lib.items[j]


def decisions(names, tables, meta):
    targets = {k:{k:v} for k,v in tables.items()}
    targets['wong2020'] = tables
    out = {}
    for kind, panels in targets.items():
        out[kind] = {}
        for variant, group in names.items():
            results = {}
            for key, candidates in group.items():
                if not candidates:
                    continue
                q = decision(candidates,panels,meta)
                q['fold_disagreement'] = abs(q['folds'][0]['theta']-q['folds'][1]['theta'])
                results[key] = q
            if '6.0' in results and '11.6' in results:
                results['delta_6_minus_11p6'] = {
                    k: float(results['6.0'][k]-results['11.6'][k])
                    for k in ('heldout','fold_disagreement')}
                results['delta_6_minus_11p6']['paired_folds'] = [
                    x['test']-y['test'] for x,y in zip(results['6.0']['folds'],results['11.6']['folds'])]
                print(kind, variant, '6 vs 11.6', *[round(results[t]['heldout'],6) for t in ('6.0','11.6')],
                      'n',results['6.0']['count'],flush=True)
            out[kind][variant] = results
    return out


def evaluate(lib, names, a, label):
    cache = a.cache if a.cache else a.out/'cache'
    cache.mkdir(exist_ok=True,parents=True)
    devices = None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    actual = set(n for group in names.values() for series in group.values() for n in series)
    lib.items = [it for it in lib.items if it['name'] in actual]
    assert set(lib.names)==actual and len(lib.names)==len(actual)
    tables = {}
    for key, scan in PANELS:
        if key!='wong2020':
            continue
        p = load_panel(key,scan)
        assert abs(p['T_K']-6.) < 1.e-7
        tab = select_panel(lib,p,cache,devices,'64')
        tables[p['key']] = tab
        dump(a.out/(label+'_'+scan+'.json'),tab)
    assert len(tables)==2
    meta = {it['name']:{k:it[k] for k in ('theta','eps','w0w1')} for it in lib.items}
    return decisions(names,tables,meta)


def numerical(a):
    """Same exact energy points in both solutions. Audit before using temperature contrasts."""
    lib = Library(names=[])
    curves, checks, catalogue = {}, {}, {}
    pool = {tag:{str(T):[] for T in (6.,11.6)} for tag in ('coarse','fine','coarse_common','fine_common')}
    for t in (104,106):
        group = {}
        for T in (6.,11.6):
            sims = []
            for root, step, tag in [(a.pilot,.25,'coarse'),(a.resolution,.125,'fine')]:
                folder=thermal_folder(root,(t,6,8),T)
                with np.load(folder/'spectrum.npz',allow_pickle=False) as archive:
                    np.testing.assert_allclose(np.diff(archive['w']), step, atol=1e-10)
                it, meta = add_checked(lib,folder)
                assert meta['T']==T and material(meta)==(t,6,8)
                if it is not None:
                    it['name']=tag+'_'+it['name']
                catalogue[tag+'_'+folder.name]=meta
                group[T,tag]=it
                if it is not None and meta['eligible']:
                    sims.append(it)
            if len(sims)==2:
                checks[str(t)+'_'+str(T)] = compare(*sims,lib.w)
        if all(it is not None and eligibility(it)['eligible'] for it in group.values()):
            rows = support(group.values(),40)
            assert len(rows)>20
            for tag in ('coarse','fine'):
                curves[tag+'_'+str(t)] = compare(group[6.,tag],group[11.6,tag],lib.w,rows[rows<=35])
                for T in (6.,11.6):
                    it=group[T,tag]
                    pool[tag][str(T)].append(it['name'])
                    common=restriction(lib,it,rows,tag+'_common')
                    pool[tag+'_common'][str(T)].append(common['name'])
    targets = evaluate(lib,pool,a,'thermal_resolution') if len(pool['coarse']['6.0']) else {}
    output=dict(energy_step_meV=[.25,.125], common_energies='every .25 meV from -110 to 110', eta_meV=.25,
                catalogue=catalogue, resolution_TV=checks, temperature_TV=curves, fits=targets,
                included=len(pool['coarse']['6.0']))
    dump(a.out/'thermal_resolution.json',output)
    for k,row in checks.items():
        print('resolution',k,row['projected']['main']['mean'],flush=True)


def aggregate(rows):
    by_family={}
    for rec in rows:
        k = (rec['eps'],rec['ratio'])
        by_family.setdefault(k,[]).append(rec['tv'])
    return dict(n=len(rows),n_families=len(by_family),
                equal_material=float(np.mean([x['tv'] for x in rows])),
                equal_family=float(np.mean([np.mean(v) for v in by_family.values()])),
                within_family=[dict(eps=k[0],ratio=k[1],mean=float(np.mean(v)),n=len(v))
                               for k,v in sorted(by_family.items())])


def matched(a):
    lib = Library()
    originals=sorted(lib.items,key=material)
    assert len(originals)==86
    roster, exclusions, checks = {}, [], []
    names={tag:{'6.0':[],'11.6':[],'kit':[]} for tag in
           ('eligible','strict','shared_rows','strict_shared_rows','matched_kit','shared_three')}
    for item in originals:
        xyz=material(item)
        record={}
        pair={}
        for T in (6.,11.6):
            folder=thermal_folder(a.grid,xyz,T)
            sim, meta=add_checked(lib,folder)
            assert meta['T']==T and material(meta)==xyz
            record[str(T)]=meta
            pair[str(T)]=sim
        roster[slug(xyz)]=record
        if not all(m['eligible'] for m in record.values()):
            exclusions.append(dict(material=slug(xyz), failed=[T for T,m in record.items() if not m['eligible']]))
            continue
        strict=all(m['strict'] for m in record.values())
        a6,a11=pair.values()
        common=support(pair.values(),40)
        r=compare(a6,a11,lib.w,common[common<=35])
        scale=compare(a11,item,lib.w,common[common<=35]) if set(common[common<=35])<=set(ticks(item)) else compare(a11,item,lib.w)
        checks.append(dict(name=slug(xyz), theta=item['theta'],eps=item['eps'],ratio=item['w0w1'],strict=strict,
                           tv=r['projected']['main']['mean'],ttv=r['total']['main']['mean'],raw=r['projected']['raw']['mean'],
                           kit_tv=scale['projected']['main']['mean'],n_pairs=len(r['fillings']),n_kit=len(scale['fillings'])))
        for tag,it in pair.items():
            names['eligible'][tag].append(it['name'])
            sh=restriction(lib,it,common,'shared_rows')
            names['shared_rows'][tag].append(sh['name'])
            if strict:
                names['strict'][tag].append(it['name'])
                names['strict_shared_rows'][tag].append(sh['name'])
        for group in ('eligible','strict'):
            if group=='eligible' or strict:
                names[group]['kit'].append(item['name'])
        triple={**pair,'kit':item}
        if eligibility(item)['eligible']:
            triple_ix=support(triple.values(),40)
            for tag,it in triple.items():
                names['matched_kit'][tag].append(it['name'])
                ss=restriction(lib,it,triple_ix,'shared_three')
                names['shared_three'][tag].append(ss['name'])
    for group in names.values():
        sizes=[len(v) for v in group.values() if v]
        assert not sizes or len(set(sizes))==1
    assert len(roster)==86 and len(exclusions)+len(checks)==86
    agg={k:aggregate([dict(row,tv=row[k]) for row in checks]) for k in ('tv','ttv','raw','kit_tv')}
    strict=[row for row in checks if row['strict']]
    if strict:
        agg['strict']=aggregate(strict)
    output=dict(temperatures=[6.,11.6], observed_tip=6., candidates=names, records=roster,
                excluded=exclusions, paired=len(checks), paired_strict=len(strict), scales=checks, estimates=agg)
    dump(a.out/'thermal_spectral.json',output)
    output['fits']=evaluate(lib,names,a,'thermal_measurement')
    output['both_scans_improved']={variant:all(bool(info[variant]) and info[variant]['delta_6_minus_11p6']['heldout']<0
           for key,info in output['fits'].items() if key!='wong2020') for variant in names}
    dump(a.out/'thermal_measured.json',output)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--cpu105', type=Path)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--resolution', type=Path)
    parser.add_argument('--grid', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--devices', default='0,1,2,3')
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    return a


def main():
    a = arguments()
    if a.reference:
        assert a.cpu105
        references(a)
    if a.pilot:
        assert a.resolution
        numerical(a)
    if a.grid:
        assert a.cache
        matched(a)


if __name__ == '__main__':
    main()
