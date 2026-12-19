"""Build the quality-controlled tables and the projected heavy-atom-C distances by site.

Usage:
    python -m frametoforce.run_qc path/to/3DStack13-1-coord.npy --out qc_out

Writes to --out:
    atoms.csv.gz   one row per atom and frame (crystal_pass, use_lattice, n_rings6, ...)
    heavy.csv      one row per heavy-atom sighting (site, distances, track, anchor flags)
    bonds.csv.gz   one row per bond (type, d_A, use_geometry)
    frames.csv     per-frame summary
    summary.json   headline numbers (C-C and heavy-C distances, anchor counts)
    qc_map_frames.png  crystal-check maps for frames 1, 6, 25, 50
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from .loader import QCParams, build_tables, load_coords, analyse_frame

MACE_SIC3_PROJ_A = 1.581   # MACE-MP-0, 5x5 supercell with 1 Si (Daniel, 15 Dec)


def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), median=round(float(np.median(x)), 4), mean=round(float(x.mean()), 4),
                std=round(float(x.std(ddof=1)), 4) if len(x) > 1 else None,
                sem=round(float(x.std(ddof=1) / np.sqrt(len(x))), 4) if len(x) > 1 else None)


def summarize(atoms, heavy, bonds, frames, p):
    out = dict(params=frames.attrs.get('params', {}))
    cc = bonds[bonds.use_geometry]
    out['CC_bond_A_qc'] = _stats(cc.d_A)
    out['CC_bond_A_all'] = _stats(bonds[bonds.type == 'C-C'].d_A)
    out['crystal_pass_counts'] = {int(r.frame): f'{int(r.n_C_pass)} of {int(r.n_C)}'
                                  for r in frames.itertuples() if r.frame in (1, 6, 25, 50)}
    tr = heavy.groupby('track').size()
    out['heavy'] = dict(sightings=int(len(heavy)), tracks=int(len(tr)), single_frame_tracks=int((tr == 1).sum()),
                        anchors=int(heavy.loc[heavy.is_anchor, 'anchor_id'].nunique()),
                        anchor_sightings=int(heavy.is_anchor.sum()),
                        nbrs_in_intact_crystal=int(heavy.nbrs_crystal_pass.sum()),
                        site_share_all=heavy.site.value_counts(normalize=True).round(3).to_dict())
    # projected heavy-C distance per sighting (mean over its C neighbours), by site
    use = heavy[heavy.zone != 'excluded']
    by_site = {}
    for site, g in use.groupby('site'):
        by_site[site] = dict(all_sightings=_stats(g.dHC_mean_A),
                             anchors_per_anchor=_stats(g[g.is_anchor].groupby('anchor_id').dHC_mean_A.mean()))
    out['heavyC_proj_A_by_site_frames_1_32'] = by_site
    strict = {}
    for site, g in use[~use.overlap].groupby('site_strict'):
        strict[site] = dict(all_sightings=_stats(g.dHC_mean_A),
                            anchors_per_anchor=_stats(g[g.is_anchor].groupby('anchor_id').dHC_mean_A.mean()))
    out['heavyC_proj_A_by_strict_site_frames_1_32'] = strict
    out['heavy']['overlap_sightings'] = int(heavy.overlap.sum())
    # anchors by number of C neighbours, all frames (as in Elena's Report 2)
    an = heavy[heavy.is_anchor].groupby('anchor_id').agg(n_C=('n_C', 'first'), d=('dHC_mean_A', 'mean'))
    out['anchors_by_nC_all_frames'] = {int(k): _stats(g.d) for k, g in an.groupby('n_C')}
    s3 = strict.get('SiC3', {}).get('all_sightings', {})
    if s3.get('n'):
        out['SiC3_vs_MACE'] = dict(data_median_A=s3['median'], MACE_proj_A=MACE_SIC3_PROJ_A,
                                   diff_A=round(s3['median'] - MACE_SIC3_PROJ_A, 4),
                                   data_median_px=round(s3['median'] / p.px_A, 2))
    return out


def plot_maps(path, out_png, p, frames=(1, 6, 25, 50)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = load_coords(path)
    fig, axs = plt.subplots(1, len(frames), figsize=(5 * len(frames), 5))
    for ax, f in zip(axs, frames):
        at, bo, _ = analyse_frame(f, data[f], p)
        C = at[at.cls == 0]
        col = np.where(C.crystal_pass, '#2a9d3a', '#d62728')
        ax.scatter(C.col_px, C.row_px, s=2, c=col)
        H = at[at.cls == 1]
        ax.scatter(H.col_px, H.row_px, s=30, facecolors='none', edgecolors='#e0a800')
        ax.set_title(f'frame {f}: {int(C.crystal_pass.sum())} of {len(C)} C pass', fontsize=10)
        ax.invert_yaxis(); ax.set_aspect(1); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out_png, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('coord')
    ap.add_argument('--out', default='qc_out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = QCParams()
    atoms, heavy, bonds, frames = build_tables(a.coord, p)
    atoms.to_csv(os.path.join(a.out, 'atoms.csv.gz'), index=False)
    heavy.to_csv(os.path.join(a.out, 'heavy.csv'), index=False)
    bonds.to_csv(os.path.join(a.out, 'bonds.csv.gz'), index=False)
    frames.to_csv(os.path.join(a.out, 'frames.csv'), index=False)
    s = summarize(atoms, heavy, bonds, frames, p)
    json.dump(s, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    plot_maps(a.coord, os.path.join(a.out, 'qc_map_frames.png'), p)
    print(json.dumps({k: s[k] for k in ('heavyC_proj_A_by_strict_site_frames_1_32', 'CC_bond_A_qc', 'crystal_pass_counts', 'heavy', 'anchors_by_nC_all_frames',
                                          'SiC3_vs_MACE') if k in s}, indent=1))


if __name__ == '__main__':
    main()
