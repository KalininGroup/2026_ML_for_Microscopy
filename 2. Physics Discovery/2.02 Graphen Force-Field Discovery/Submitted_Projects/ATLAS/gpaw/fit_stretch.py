"""
Collect the stretch scan (and the extra in-plane / out-of-plane / rattle sets):
table, Morse fit, plot and .extxyz for the ML potential.

Usage:  python fit_stretch.py            production results (ecut 612)
        python fit_stretch.py --fast     the cheap test results (ecut 300)
Writes results/stretch/stretch_table_ecut<E>.csv, stretch_fit_ecut<E>.json, stretch_ecut<E>.png
stretch_scans_ecut<E>.csv (in-plane, out-of-plane, rattles)
and export/SiC3_stretch_<mode>_GPAW.extxyz for every mode (production only).

Energies: dE(r) = E(r) - E(frozen, r = 1.766 A) (the relaxed SiC3), in eV.
Morse  U(r) = D (1 - exp(-a (r - r0)))^2 + c, fitted to r <= FIT_MAX with D, a, r0, c all free
(default), or with D fixed via --D (e.g. --D 2.5 or --D 7.5). Curvature along the bond k = 2 D a^2.
The scan reaches only ~1 eV above the minimum, so the fitted D is an extrapolation: quote r0, k and a,
and D only as a range (compare the 7-8 eV Si removal energy). A fixed D = 2.5 eV does not fit the
production data (r0 shifts by 0.015-0.03 A, rms 26-79 meV). The cubic term of a local
polynomial fit (|r - r_min| <= 0.15 A) gives the anharmonicity without assuming a Morse shape.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db import connect
from ase.io import write

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s  # noqa: E402

D_GUESS = 5.0      # eV, starting value for the free-D fit (not a literature value)
FIT_MAX = 2.10     # A; points beyond are shown but not fitted
R_EQ = 1.766


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('--fast', action='store_true', help='read the cheap test results (ecut 300)')
    p.add_argument('--D', type=float, default=None,
                   help='fix the Morse depth to this value in eV (default: fit D freely)')
    return p.parse_args()


def load(ecut):
    rows = []
    for path in sorted((s.RESULTS_DIR / 'stretch').glob('stretch_*.db')):
        for row in connect(path).select(ecut=ecut):
            if row.natoms > 0:
                rows.append(row)
    return sorted(rows, key=lambda r: (r.mode, r.r, r.get('snap', 0)))


def morse(r, a, r0, c, D):
    return D * (1 - np.exp(-a * (r - r0))) ** 2 + c


def fit_morse(r, e, D=None):
    """Morse fit to r <= FIT_MAX. D=None: D is a free parameter; otherwise D is fixed to that value."""
    from scipy.optimize import curve_fit
    m = r <= FIT_MAX + 1e-6
    free = D is None
    if m.sum() < (4 if free else 3):
        return None
    import warnings
    r0_guess = r[m][np.argmin(e[m])]
    with warnings.catch_warnings():   # with as many points as parameters there is no error estimate (NaN)
        warnings.simplefilter('ignore')     # to stop curve_fit printing a harmless warning on small fits
        try:
            if free:
                p, cov = curve_fit(lambda x, a, r0, c, d: morse(x, a, r0, c, d), r[m], e[m],
                                   p0=[1.5, r0_guess, 0.0, D_GUESS],
                                   bounds=([0.1, 1.4, -1.0, 0.1], [10.0, 2.2, 1.0, 100.0]), maxfev=20000)
            else:
                p, cov = curve_fit(lambda x, a, r0, c: morse(x, a, r0, c, D), r[m], e[m],
                                   p0=[1.7, r0_guess, 0.0], maxfev=20000)
        except RuntimeError as exc:
            print(f'warning: Morse fit failed ({exc})')
            return None
    err = np.sqrt(np.diag(cov)) if np.all(np.isfinite(cov)) else [np.nan] * len(p)
    a, r0, c = p[:3]
    d = float(p[3]) if free else float(D)
    rms = float(np.sqrt(np.mean((morse(r[m], a, r0, c, d) - e[m]) ** 2)))
    return dict(D_free=free, D_eV=d, D_err=float(err[3]) if free else None,
                D_note='extrapolated: the scan reaches ~1 eV, quote D only as a range' if free else 'fixed by --D',
                a_per_A=float(a), a_err=float(err[0]), r0_A=float(r0), r0_err=float(err[1]),
                offset_eV=float(c), k_eV_per_A2=float(2 * d * a * a), rms_eV=rms, n_points=int(m.sum()),
                n_params=4 if free else 3, fit_max_A=FIT_MAX)


def fit_poly(r, e):
    """Local cubic around the lowest point: E = k/2 x^2 + k3/6 x^3 + ... (x = r - r_min)."""
    rmin = r[np.argmin(e)]
    m = np.abs(r - rmin) <= 0.15 + 1e-6
    if m.sum() < 4:
        return None
    c3, c2, c1, c0 = np.polyfit(r[m] - rmin, e[m], 3)
    return dict(k_eV_per_A2=float(2 * c2), k3_eV_per_A3=float(6 * c3), around_A=float(rmin), n_points=int(m.sum()))


def main():
    args = parse_args()
    ecut = 300 if args.fast else s.ECUT
    rows = load(ecut)
    if not rows:
        sys.exit(f'no stretch results with ecut {ecut} in {s.RESULTS_DIR / "stretch"}')
    ref = [r for r in rows if r.mode == 'frozen' and abs(r.r - R_EQ) < 1e-3]
    e_ref = ref[0].energy if ref else min(r.energy for r in rows)
    if not ref:
        print(f'warning: no frozen r = {R_EQ} point, energies are relative to the lowest point')

    out = s.RESULTS_DIR / 'stretch'
    table = []
    for row in [x for x in rows if x.mode in ('frozen', 'relaxed')]:
        d = row.data
        table.append(dict(mode=row.mode, r_A=row.r, E_eV=row.energy, dE_eV=row.energy - e_ref,
                          r_measured_A=d.get('r_A'),
                          other_bond_1_A=d.get('other_bonds_A', [None, None])[0],
                          other_bond_2_A=d.get('other_bonds_A', [None, None])[1],
                          dz_Si_vs_neighbours_A=d.get('dz_Si_vs_neighbours_A'),
                          steps=d.get('steps'), fmax_reached=d.get('fmax_reached')))
    csv_path = out / f'stretch_table_ecut{ecut}.csv'
    if not table:
        sys.exit('no frozen/relaxed stretch points yet')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    fits = {}
    for mode in ('frozen', 'relaxed'):
        t = [x for x in table if x['mode'] == mode]
        if not t:
            continue
        r = np.array([x['r_A'] for x in t])
        e = np.array([x['dE_eV'] for x in t])
        fits[mode] = dict(morse=fit_morse(r, e, args.D), poly=fit_poly(r, e))
    fits['reference'] = dict(E_ref_eV=e_ref, ecut=ecut, kpts=list(s.KPTS['size']) if not args.fast else [2, 2, 1])
    json.dump(fits, open(out / f'stretch_fit_ecut{ecut}.json', 'w'), indent=2)

    # ---- print ----
    print(f'{"mode":8s} {"r":>6s} {"r meas":>7s} {"dE (eV)":>9s} {"other bonds":>14s} {"dz":>6s} {"steps":>5s} {"fmax":>6s}')
    for x in table:
        ob = f'{x["other_bond_1_A"]:.3f},{x["other_bond_2_A"]:.3f}' if x['other_bond_1_A'] else ''
        print(f'{x["mode"]:8s} {x["r_A"]:6.3f} {x["r_measured_A"]:7.3f} {x["dE_eV"]:9.4f} {ob:>14s} '
              f'{x["dz_Si_vs_neighbours_A"]:6.3f} {x["steps"]!s:>5s} {x["fmax_reached"]:6.3f}')
    print(json.dumps(fits, indent=2))

    # ---- extra sets: in-plane, out-of-plane, rattles ----
    extra = []
    for row in rows:
        if row.mode not in ('inplane', 'outofplane', 'rattle'):
            continue
        d = row.data
        f = row.forces
        extra.append(dict(mode=row.mode, x_A=row.r, snap=row.get('snap', ''), dE_eV=row.energy - e_ref,
                          r_SiC_A=d.get('r_A'), dz_Si_vs_neighbours_A=d.get('dz_Si_vs_neighbours_A'),
                          fmax_eV_A=float(np.linalg.norm(f, axis=1).max())))
    if extra:
        with open(out / f'stretch_scans_ecut{ecut}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(extra[0]))
            w.writeheader()
            w.writerows(extra)
        print(f'\n{"mode":10s} {"x/stdev":>7s} {"frame":>5s} {"dE (eV)":>9s} {"Si-C1":>6s} {"dz":>6s} {"fmax":>6s}')
        for x in extra:
            print(f'{x["mode"]:10s} {x["x_A"]:7.3f} {x["snap"]!s:>5s} {x["dE_eV"]:9.4f} {x["r_SiC_A"]:6.3f} '
                  f'{x["dz_Si_vs_neighbours_A"]:6.3f} {x["fmax_eV_A"]:6.2f}')
        ip = sorted([(x['x_A'], x['dE_eV']) for x in extra if x['mode'] == 'inplane'] + [(0.0, 0.0)])
        if len(ip) >= 4:
            xs, es = np.array(ip).T
            m = np.abs(xs) <= 0.16 + 1e-6
            k = 2 * np.polyfit(xs[m], es[m], 2)[0] if m.sum() >= 3 else float('nan')
            at24 = {f'{v:+.2f}': float(es[np.isclose(xs, v)][0]) for v in (-0.24, 0.24) if np.isclose(xs, v).any()}
            fits['inplane'] = dict(k_eV_per_A2=float(k), dE_at_pm024_eV=at24,
                                   note='+ = away from the C; compare QE k = 38.3, +1.33/+0.92 eV at +-0.24 A')
            print('in-plane:', json.dumps(fits['inplane']))
        json.dump(fits, open(out / f'stretch_fit_ecut{ecut}.json', 'w'), indent=2)

    # ---- plot ----
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4))
        rr = np.linspace(1.5, 2.65, 300)
        for mode, col in (('frozen', 'tab:blue'), ('relaxed', 'tab:orange')):
            t = [x for x in table if x['mode'] == mode]
            if not t:
                continue
            ax.plot([x['r_A'] for x in t], [x['dE_eV'] for x in t], 'o', color=col, label=f'GPAW {mode}')
            m = fits[mode]['morse']
            if m:
                dlab = f'D {m["D_eV"]:.1f} eV ' + ('free' if m['D_free'] else 'fixed')
                ax.plot(rr, morse(rr, m['a_per_A'], m['r0_A'], m['offset_eV'], m['D_eV']), '-', color=col, lw=1,
                        label=f'Morse fit (r0 {m["r0_A"]:.3f} A, k {m["k_eV_per_A2"]:.1f} eV/A$^2$, {dlab})')
        ax.axvline(FIT_MAX, color='grey', ls=':', lw=1)
        ax.set_xlabel('3-D Si-C distance r (A)')
        ax.set_ylabel('E(r) - E(relaxed SiC$_3$) (eV)')
        ax.set_title(f'SiC$_3$ Si-C stretch, GPAW PBE, ecut {ecut} eV' + (' (TEST)' if args.fast else ''))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f'stretch_ecut{ecut}.png', dpi=200)
    except ImportError:
        print('matplotlib not installed: no plot')

    # ---- extxyz for the ML potential (production only) ----
    if not args.fast:
        s.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        for mode in ('frozen', 'relaxed', 'inplane', 'outofplane', 'rattle'):
            frames = []
            for row in rows:
                if row.mode != mode:
                    continue
                at = row.toatoms()
                at.calc = SinglePointCalculator(at, energy=row.energy, forces=row.forces)
                at.info.update(structure='SiC3', kind=f'stretch_{mode}', code='GPAW', xc=s.XC, ecut=ecut,
                               **({'stdev': float(row.r), 'snap': int(row.snap)} if mode == 'rattle'
                                  else {'r_SiC' if mode in ('frozen', 'relaxed') else 'offset': float(row.r)}))
                frames.append(at)
            if frames:
                write(s.EXPORT_DIR / f'SiC3_stretch_{mode}_GPAW.extxyz', frames, format='extxyz')
                print(f'{mode}: {len(frames)} configurations -> export/SiC3_stretch_{mode}_GPAW.extxyz')
    print(f'table -> {csv_path}')


if __name__ == '__main__':
    main()
