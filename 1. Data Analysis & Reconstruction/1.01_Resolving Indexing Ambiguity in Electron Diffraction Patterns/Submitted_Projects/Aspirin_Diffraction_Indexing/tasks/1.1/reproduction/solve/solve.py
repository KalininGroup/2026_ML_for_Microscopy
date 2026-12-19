"""Blind solution driver: table -> space group from data -> charge flipping (fixed
seeds) -> peak interpretation -> model -> refinement -> files.
Usage: solve.py table.csv --cell a,b,c,al,be,ga --out DIR [--tries N] [--seed S] [--swap] [--dmin D]"""
import sys, os, json, argparse, io, random, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, interpret as IT, model as MD
from cctbx import maptbx
from cctbx.array_family import flex
from smtbx.ab_initio import charge_flipping as CF


def run(table, cell, out, tries=12, seed=1, swap=False, dmin=0.0, sg=None, npeaks=20, iters=1500):
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'solve.log'), 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s); print(s, file=log); log.flush()
    H, I, s = C.read_table(table)
    if swap:
        H = C.swap_ac(H)
    tab = C.absence_table(H, I, s)
    sg_data, why = C.choose_space_group(tab)
    say('table', table, 'rows', len(I), 'sha256', hashlib.sha256(open(table, 'rb').read()).hexdigest())
    say('space group from data:', sg_data, why)
    sg = sg or sg_data
    arr = C.merged(C.intensity_array(H, I, s, cell, sg))
    if dmin > 0:
        arr = arr.resolution_filter(d_min=dmin)
    arr = arr.select(~arr.sys_absent_flags().data())
    f = C.amplitudes(arr)
    say('space group used:', sg, '| unique reflections', f.size(), 'd_min', round(f.d_min(), 3), 'completeness', round(f.completeness(), 3))
    attempts = []
    best = None
    for t in range(tries):
        random.seed(seed + t); flex.set_random_seed(seed + t)
        err = None
        for norm_name, norm_fn in (('quasi-E', CF.amplitude_quasi_normalisations), ('none', None)):
            kw = dict(normalisations_for=norm_fn) if norm_fn else {}
            try:
                solving = CF.solving_iterator(CF.weak_reflection_improved_iterator(delta=None), f,
                                              yield_during_delta_guessing=True, yield_solving_interval=1,
                                              max_attempts_to_get_phase_transition=2, max_solving_iterations=iters,
                                              max_attempts_to_get_sharp_correlation_map=2, min_cc_peak_height=0.5, **kw)
                CF.loop(solving, verbose=False, out=io.StringIO())
                break
            except AssertionError as e:
                # cctbx quasi-normalisation needs populated resolution shells; fall back to plain amplitudes
                err = 'quasi-E normalisation failed (empty or non-positive resolution shell)'
                random.seed(seed + t); flex.set_random_seed(seed + t)
        rec = dict(attempt=t, seed=seed + t, phase_transition=bool(solving.had_phase_transition), matched=0, normalisation=norm_name)
        if err:
            rec['note'] = err
        if solving.had_phase_transition and solving.f_calc_solutions:
            f_calc, shift, cc = solving.f_calc_solutions[0]
            pk = f_calc.fft_map(symmetry_flags=maptbx.use_space_group_symmetry).peak_search(
                maptbx.peak_search_parameters(interpolate=True, min_distance_sym_equiv=1.0, max_clusters=40), verify_symmetry=False)
            sites = np.array([list(x) for x in pk.all().sites()]); heights = np.array(list(pk.all().heights()))
            n, mapping, cart, par, fr = IT.find_molecule(sites, cell, sg, nmax=npeaks)
            rec.update(cc=float(cc), matched=int(n), peak_ranks=sorted(int(par[v]) for v in mapping.values()))
            if n == 13:
                names, el, frac, bonds, order = MD.build(mapping, cart, cell, sg)
                frr, u, st = MD.refine(names, el, frac, f, cell, sg)
                rec.update(r1_start=st['r1_start'], r1=st['r1'])
                cand = dict(rec=rec, names=names, el=el, frac0=frac, frac=frr, u=u, stats=st, bonds=bonds, order=order)
                if best is None or st['r1'] < best['stats']['r1']:
                    best = cand
        attempts.append(rec)
        say('attempt', t, json.dumps(rec))
    n_full = sum(a['matched'] == 13 for a in attempts)
    summary = dict(table=os.path.abspath(table), cell=cell, swap=swap, space_group_from_data=sg_data, space_group_used=sg,
                   absence_evidence=why, absences=tab, n_reflections=int(f.size()), d_min=float(f.d_min()),
                   tries=tries, seed=seed, attempts=attempts, n_phase_transition=sum(a['phase_transition'] for a in attempts),
                   n_full_molecule=n_full, success_rate=n_full / tries,
                   mean_matched_fraction=float(np.mean([a['matched'] for a in attempts]) / 13))
    if best is not None:
        geo0 = MD.geometry(best['frac0'], best['bonds'], best['order'], cell)
        geo = MD.geometry(best['frac'], best['bonds'], best['order'], cell)
        summary['model'] = dict(attempt=best['rec']['attempt'], names=best['names'], elements=best['el'],
                                frac_peaks=np.round(best['frac0'], 5).tolist(), frac_refined=np.round(best['frac'], 5).tolist(),
                                u_iso=np.round(best['u'], 4).tolist(), r1_peaks=best['stats']['r1_start'], r1_refined=best['stats']['r1'],
                                bond_lengths_peaks=geo0, bond_lengths_refined=geo)
        frs, us, sts = MD.refine(best['names'], best['el'], best['frac0'], f, cell, sg, restraints=(best['bonds'], best['order']))
        summary['model'].update(frac_restrained=np.round(frs, 5).tolist(), u_iso_restrained=np.round(us, 4).tolist(),
                                r1_restrained=sts['r1'], bond_lengths_restrained=MD.geometry(frs, best['bonds'], best['order'], cell))
        say('restrained refinement R1', round(sts['r1'], 4), 'bond lengths:', {k: round(v, 2) for k, v in summary['model']['bond_lengths_restrained'].items()})
        info = dict(table_sha256=hashlib.sha256(open(table, 'rb').read()).hexdigest(), r1=round(best['stats']['r1'], 4),
                    space_group=sg, charge_flipping_seed=best['rec']['seed'])
        MD.write_cif(os.path.join(out, 'model_refined.cif'), best['names'], best['el'], best['frac'], best['u'], cell, sg, info)
        MD.write_cif(os.path.join(out, 'model_restrained.cif'), best['names'], best['el'], frs, us, cell, sg, dict(info, r1=round(sts['r1'], 4), restraints='textbook bond lengths, sigma 0.03 A'))
        MD.write_cif(os.path.join(out, 'model_peaks.cif'), best['names'], best['el'], best['frac0'], np.full(len(best['el']), 0.05), cell, sg, info)
        say('best model: attempt', best['rec']['attempt'], 'R1 peaks', round(best['stats']['r1_start'], 4), 'R1 refined', round(best['stats']['r1'], 4))
        say('bond lengths refined:', {k: round(v, 2) for k, v in geo.items()})
    say('full-molecule solutions:', n_full, 'of', tries)
    json.dump(summary, open(os.path.join(out, 'solve_summary.json'), 'w'), indent=1)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('table'); ap.add_argument('--cell', default='11.429,6.597,11.395,90,95.75,90')
    ap.add_argument('--out', required=True); ap.add_argument('--tries', type=int, default=12); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--swap', action='store_true'); ap.add_argument('--dmin', type=float, default=0.0); ap.add_argument('--sg', default=None)
    a = ap.parse_args()
    run(a.table, [float(x) for x in a.cell.split(',')], a.out, a.tries, a.seed, a.swap, a.dmin, a.sg)
