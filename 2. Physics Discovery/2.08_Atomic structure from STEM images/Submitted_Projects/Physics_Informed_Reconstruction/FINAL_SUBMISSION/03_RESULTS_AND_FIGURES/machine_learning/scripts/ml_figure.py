"""Figure_ML_Performance: Machine Learning Enhancement of Physics-Guided Crystal Reconstruction.
Data organisation + plotting only. No training, no frozen-model change, no official-test data.
Run from anywhere:  python ml_figure.py   (needs numpy, pandas, matplotlib, pillow)"""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

import os
T = Path(os.environ.get('TASK28_ROOT', Path(__file__).resolve().parents[2]))   # Task_2.8 root (set TASK28_ROOT if the script is moved)
OUT = T/'Phase_X_Final_Submission/FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/machine_learning'
SD = OUT/'source_data'; PN = OUT/'panels'; BK = OUT/'backup'
for d in (OUT, SD, PN, BK): d.mkdir(parents=True, exist_ok=True)
SRC = dict(
    val_truth=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/structures/validation.jsonl',
    val_image=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/images/{}.png',
    b3_pred=T/'Final_Submission/validation/B3_predictions.json',
    bh3_pred=T/'Final_Submission/validation/BH3_predictions.json',
    et_pred=T/'06ML_independent_machine_learning/06_thickness_regression/validation_B3_ET.csv',
    bh3_detail=T/'Chuhui_Integration_Audit/validation_detail.csv',
    lgbm_detail=T/'Chuhui_Integration_Audit/picker_detail.csv',
    importance=T/'Phase_X_Final_Submission/FINAL_SUBMISSION/02_RESEARCH_KNOWLEDGE_BASE/feature_importance_2209_booster.csv',
    val110=T/'Phase_X_Final_Submission/_figsrc/val_work/val_110.json',
    tr800_cand=T/'Phase_IX_Independent_Training/04_oof_candidate_cache/reuse800/*.parquet',
    tr800_oof=T/'Phase_IX_Independent_Training/08_training_readiness/frozen_round1/round1_oof_scores.parquet',
    tr800_results=T/'Phase_IX_Independent_Training/08_training_readiness/frozen_round1/round1_results.csv')

# ---------------- style ----------------
TXT, TXT2, GRID = '#191919', '#666666', '#e5e5e5'
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600', magenta='#ee7fac', green='#008a17', violet='#6a4ce2', red='#ec4647', grey='#9c9c9c')
EL = {'Ti': '#7f7f86', 'N': '#3050f8', 'F': '#6cc24a'}          # Jmol-like element colours, fixed across panels
def setstyle(fs):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': fs, 'axes.titlesize': fs + 0.5, 'axes.labelsize': fs,
        'xtick.labelsize': fs - 1, 'ytick.labelsize': fs - 1, 'legend.fontsize': fs - 1, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT,
        'xtick.color': TXT2, 'ytick.color': TXT2, 'text.color': TXT, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
        'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.linewidth': 0.7,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
def letter(ax, s, dx=-0.16, dy=1.04): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=plt.rcParams['font.size'] + 3, fontweight='bold', va='bottom')
def save(fig, path, dpi=600):
    for ext in ('png', 'pdf', 'svg'): fig.savefig(f'{path}.{ext}', dpi=dpi if ext == 'png' else None)
    plt.close(fig)

# ---------------- data ----------------
def hc(L, frac):
    """h = c - largest vacuum gap along c; same definition as Final_Competition_Frozen/runtime/thickness.py (truth targets)."""
    L = np.array(L, float); c = np.linalg.norm(L[2]); z = np.sort(np.array(frac, float)[:, 2] % 1)
    v = np.diff(np.r_[z, z[0] + 1]).max()*c; return c - v, c
def stats(p, t):
    e = p - t; ss = ((t - t.mean())**2).sum()
    return dict(n=len(t), MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()), R2=1 - (e**2).sum()/ss)

def build():
    truth = {}
    for l in open(SRC['val_truth']):
        a = json.loads(l)['raw']; truth[a['sid']] = a
    # (a) H3: per-sample h, c (Validation 473)
    b3 = {p['sample_id']: hc(p['lattice'], p['frac']) for p in json.load(open(SRC['b3_pred']))}
    bh3 = {p['sample_id']: hc(p['lattice'], p['frac']) for p in json.load(open(SRC['bh3_pred']))}
    et = pd.read_csv(SRC['et_pred']).set_index('sample_id')
    A = pd.DataFrame([dict(sample_id=i, h_true=hc(truth[i]['L_A'], truth[i]['frac'])[0], c_true=hc(truth[i]['L_A'], truth[i]['frac'])[1],
                           h_B3=b3[i][0], c_B3=b3[i][1], h_B3H3=bh3[i][0], c_B3H3=bh3[i][1], h_ET_raw=et.h[i], c_ET_raw=et.sum_c[i]) for i in sorted(truth)])
    A.to_csv(SD/'panel_a_H3_validation_per_sample.csv', index=False)
    SA = pd.DataFrame([dict(quantity=q, model=m, **stats(A[f'{q}_{m}'].to_numpy(), A[f'{q}_true'].to_numpy())) for q in ('h', 'c') for m in ('B3', 'B3H3')])
    SA.to_csv(SD/'panel_a_H3_statistics.csv', index=False)
    # (b) paired Cartesian RMSD (Validation 473)
    vd = pd.read_csv(SRC['bh3_detail']); vd = vd[vd.model == 'B3+H3'].set_index('id'); pk = pd.read_csv(SRC['lgbm_detail']).set_index('id')
    B = pd.DataFrame(dict(rmsd_B3H3=vd.rms, rmsd_LightGBM=pk.rms, hit_B3H3=vd.hit, hit_LightGBM=pk.hit, picked_B3_rank=pk['rank'])); B.index.name = 'sample_id'
    reg_b, reg_a = B.rmsd_B3H3.notna(), B.rmsd_LightGBM.notna()
    B['registration'] = np.select([reg_b & reg_a, reg_b & ~reg_a, ~reg_b & reg_a], ['both', 'B3H3_only', 'LightGBM_only'], 'neither')
    d = B.rmsd_LightGBM - B.rmsd_B3H3
    B['change'] = np.where(B.registration != 'both', '', np.where(d < -1e-6, 'improved', np.where(d > 1e-6, 'worsened', 'unchanged')))
    B.to_csv(SD/'panel_b_paired_validation_per_sample.csv')
    P = B[B.registration == 'both']
    SB = dict(N_total=len(B), paired_N=len(P), mean_before=P.rmsd_B3H3.mean(), mean_after=P.rmsd_LightGBM.mean(),
              median_before=P.rmsd_B3H3.median(), median_after=P.rmsd_LightGBM.median(),
              relative_reduction=1 - P.rmsd_LightGBM.mean()/P.rmsd_B3H3.mean(), improved=int((P.change == 'improved').sum()),
              worsened=int((P.change == 'worsened').sum()), unchanged=int((P.change == 'unchanged').sum()),
              crossed_below_0p1=int(((P.rmsd_B3H3 >= .1) & (P.rmsd_LightGBM < .1)).sum()), crossed_above_0p1=int(((P.rmsd_B3H3 < .1) & (P.rmsd_LightGBM >= .1)).sum()),
              registered_B3H3=int(reg_b.sum()), registered_LightGBM=int(reg_a.sum()), unregistered_B3H3_only_registered=int((B.registration == 'B3H3_only').sum()),
              LightGBM_only_registered=int((B.registration == 'LightGBM_only').sum()), unregistered_both=int((B.registration == 'neither').sum()),
              strict_hits_B3H3_of_473=int(B.hit_B3H3.sum()), strict_hits_LightGBM_of_473=int(B.hit_LightGBM.sum()), picks_changed_vs_rank1=int((B.picked_B3_rank != 1).sum()),
              change_threshold_A=1e-6)
    pd.Series(SB).to_csv(SD/'panel_b_paired_statistics.csv', header=['value'])
    # (c) feature importance with physical names
    names = {
        'fit_rmse_d1': ('Image-fit residual vs. rank-1 candidate', 'Image fitting'),
        'fit_rmse_dmin': ('Image-fit residual vs. best in Top-10', 'Image fitting'),
        'image_term_d1': ('Image-score term vs. rank-1 candidate', 'Image fitting'),
        'fwd_nrmse_d1': ('Forward-STEM nRMSE vs. rank-1 candidate', 'Forward STEM consistency'),
        'fwd_nrmse_dmin': ('Forward-STEM nRMSE vs. best in Top-10', 'Forward STEM consistency'),
        'cnt_sig_col': ('Library count of column-stacking order', 'Crystallographic priors'),
        'p_sig_col': ('Prior prob. of column-stacking order', 'Crystallographic priors'),
        'p_sig_col_dmin': ('Stacking-order prior vs. Top-10 minimum', 'Crystallographic priors'),
        'outer_col': ('Periodic group of outer-layer atoms', 'Layer chemistry'),
        'outer_halogen': ('Halogen fraction in outer layers', 'Layer chemistry'),
        'h_d1': ('Slab thickness vs. rank-1 candidate', 'Out-of-plane geometry'),
        'h': ('Slab thickness h (H3)', 'Out-of-plane geometry'),
        'c': ('Cell length c = h + vacuum (H3)', 'Out-of-plane geometry'),
        'B3_rank': ('Physics (B3) rank', 'Physics-based ranking'),
        'rank_in': ('Physics (B3) rank, duplicate input', 'Physics-based ranking')}
    F = pd.read_csv(SRC['importance']).sort_values('gain_share', ascending=False).head(15).reset_index(drop=True)
    F['physical_name'] = F.feature.map(lambda k: names[k][0]); F['category'] = F.feature.map(lambda k: names[k][1])
    F = F.rename(columns={'gain_share': 'normalised_gain_share_of_all_55', 'split': 'n_splits'})
    F.to_csv(SD/'panel_c_feature_importance_top15.csv', index=False)
    # (d) Validation sample 110
    v = json.load(open(SRC['val110'])); r1 = [p for p in json.load(open(SRC['bh3_pred'])) if p['sample_id'] == 110][0]
    S = {'Ground truth': (v['truth']['L_A'], v['truth']['frac'], v['truth']['elements']),
         'Before ML (B3 rank 1 + H3)': (r1['lattice'], r1['frac'], r1['elements']),
         'After ML (LightGBM pick, B3 rank 2)': (v['pick']['lattice'], v['pick']['frac'], v['pick']['elements'])}
    rows = []
    for k, (L, f, el) in S.items():
        L = np.array(L, float); X = np.array(f, float)@L
        ang = np.arctan2(L[0, 1], L[0, 0]); R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])   # rotate a1 onto +x (pure rotation)
        xy = X[:, :2]@R.T; z = X[:, 2] - X[:, 2].mean()
        for i, e in enumerate(el): rows.append(dict(structure=k, atom=i, element=e, x_A=xy[i, 0], y_A=xy[i, 1], z_centred_A=z[i],
                                                    a1x=(L[0, :2]@R.T)[0], a1y=(L[0, :2]@R.T)[1], a2x=(L[1, :2]@R.T)[0], a2y=(L[1, :2]@R.T)[1], c_A=np.linalg.norm(L[2])))
    D = pd.DataFrame(rows); D.to_csv(SD/'panel_d_val110_structures_cartesian.csv', index=False)
    # per-layer z comparison (atoms of each element matched by z order; display only)
    lay = []
    for k in S:
        g = D[D.structure == k].sort_values('z_centred_A')
        for j, (e, z) in enumerate(zip(g.element, g.z_centred_A)): lay.append(dict(layer=j + 1, element=e, structure=k, z=z))
    Lz = pd.DataFrame(lay).pivot_table(index=['layer', 'element'], columns='structure', values='z').reset_index()
    for k in list(S)[1:]: Lz[f'abs_dz_{k}'] = (Lz[k] - Lz['Ground truth']).abs()
    Lz.to_csv(SD/'panel_d_val110_layer_heights.csv', index=False)
    Pool = pd.DataFrame(v['pool']); Top = Pool[Pool.in_top10 == 1].sort_values('B3_rank')[['B3_rank', 'candidate_id', 'picker_score', 'registered', 'rms', 'xy', 'dz', 'thickness', 'sg', 'sg_equal', 'roles_equal', 'layer_seq_equal', 'comp_equal']]
    Top.to_csv(SD/'panel_d_val110_top10_candidates.csv', index=False)
    # Additional: Training 800 strict OOF (different split; never combined with Validation)
    X8 = pd.concat(pd.read_parquet(p, columns=['sample_id', 'candidate_id', 'B3_rank', 'y_rms', 'y_hit']) for p in sorted(glob.glob(str(SRC['tr800_cand']))))
    O8 = pd.read_parquet(SRC['tr800_oof'], columns=['sample_id', 'candidate_id', 'R_SM'])
    M = X8.merge(O8, on=['sample_id', 'candidate_id'], how='inner')
    b = M[M.B3_rank == 1].set_index('sample_id'); o = M.loc[M.groupby('sample_id').R_SM.idxmax()].set_index('sample_id')
    E8 = pd.DataFrame(dict(rmsd_B3_rank1=b.y_rms, hit_B3_rank1=b.y_hit, rmsd_LightGBM_OOF=o.y_rms, hit_LightGBM_OOF=o.y_hit, picked_B3_rank=o.B3_rank)); E8.index.name = 'sample_id'
    E8.to_csv(SD/'additional_training800_oof_per_sample.csv')
    ref = pd.read_csv(SRC['tr800_results']).set_index('model')
    chk = dict(N=len(E8), B3_registered=int(E8.rmsd_B3_rank1.notna().sum()), B3_hits=int(E8.hit_B3_rank1.sum()), OOF_registered=int(E8.rmsd_LightGBM_OOF.notna().sum()), OOF_hits=int(E8.hit_LightGBM_OOF.sum()),
               ref_B3_hits=int(ref.loc['B3top1', 'strict_hits']), ref_OOF_hits=int(ref.loc['R_SM', 'strict_hits']), ref_B3_registered=int(ref.loc['B3top1', 'registered']), ref_OOF_registered=int(ref.loc['R_SM', 'registered']))
    assert chk['B3_hits'] == chk['ref_B3_hits'] and chk['OOF_hits'] == chk['ref_OOF_hits'] and chk['B3_registered'] == chk['ref_B3_registered'] and chk['OOF_registered'] == chk['ref_OOF_registered'], chk
    S8 = []
    for k, col, hit in [('Physics rank 1 (B3)', 'rmsd_B3_rank1', 'hit_B3_rank1'), ('LightGBM OOF (R_SM replica)', 'rmsd_LightGBM_OOF', 'hit_LightGBM_OOF')]:
        x = E8[col].dropna()
        S8.append(dict(model=k, N=len(E8), registered=len(x), unregistered=len(E8) - len(x), mean=x.mean(), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75),
                       frac_rmsd_lt_0p1_of_registered=(x < .1).mean(), strict_hits=int(E8[hit].sum()), strict_hit_rate_of_N=E8[hit].mean()))
    S8 = pd.DataFrame(S8); S8.to_csv(SD/'additional_training800_statistics.csv', index=False)
    return A, SA, B, SB, F, D, Lz, Top, E8, S8, v

# ---------------- panels ----------------
def draw_a(axs, A, SA, compact=False):
    for ax, q, lab in zip(axs, ('h', 'c'), ('slab thickness h', 'lattice parameter c')):
        t = A[f'{q}_true']; lo, hi = (min(t.min(), A[f'{q}_B3'].min(), A[f'{q}_B3H3'].min()), max(t.max(), A[f'{q}_B3'].max(), A[f'{q}_B3H3'].max()))
        pad = .04*(hi - lo); lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=TXT2, lw=0.8, ls='--', zorder=1)
        ax.scatter(t, A[f'{q}_B3'], s=5 if not compact else 3, color=C['grey'], alpha=.55, lw=0, label='Before H3 (B3 template heights)', zorder=2)
        ax.scatter(t, A[f'{q}_B3H3'], s=5 if not compact else 3, color=C['blue'], alpha=.75, lw=0, label='With H3 (ExtraTrees)', zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(f'True {q} (Å)'); ax.set_ylabel(f'Predicted {q} (Å)')
        s0 = SA[(SA.quantity == q) & (SA.model == 'B3')].iloc[0]; s1 = SA[(SA.quantity == q) & (SA.model == 'B3H3')].iloc[0]
        ax.text(0.03, 0.97, f"N = {int(s1.n)}\nMAE {s0.MAE:.3f} → {s1.MAE:.3f} Å\nRMSE {s0.RMSE:.3f} → {s1.RMSE:.3f} Å\nR² {s0.R2:.2f} → {s1.R2:.2f}",
                transform=ax.transAxes, va='top', fontsize=plt.rcParams['font.size'] - 1.5, linespacing=1.25)
        ax.set_title(f'H3: {lab}', loc='left')
    axs[0].legend(loc='lower right', handletextpad=0.2, borderaxespad=0.2, markerscale=2.5, fontsize=plt.rcParams['font.size'] - 2, frameon=True, framealpha=0.85, edgecolor='none', facecolor='white')

def draw_b(ax, B, SB, compact=False):
    P = B[B.registration == 'both']; lo, hi = 5e-4, 4.0
    xs = np.array([lo, hi])
    ax.fill_between(xs, lo, xs, color=C['green'], alpha=.06, lw=0); ax.fill_between(xs, xs, hi, color=C['red'], alpha=.06, lw=0)
    ax.plot(xs, xs, color=TXT2, lw=0.8, ls='--')
    ax.axhline(.1, color=TXT, lw=0.7, ls=':'); ax.axvline(.1, color=TXT, lw=0.7, ls=':')
    for ch, col, lab in [('unchanged', C['grey'], 'Unchanged'), ('worsened', C['red'], 'Worse'), ('improved', C['green'], 'Improved')]:
        g = P[P.change == ch]; ax.scatter(g.rmsd_B3H3.clip(lo), g.rmsd_LightGBM.clip(lo), s=6 if not compact else 4, color=col, alpha=.75, lw=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('RMSD before learned ranking (Å)\n(B3 + H3)'); ax.set_ylabel('RMSD after learned ranking (Å)\n(B3 + H3 + LightGBM)')
    fs = plt.rcParams['font.size'] - 1.5
    nn = SB['unregistered_B3H3_only_registered'] + SB['LightGBM_only_registered'] + SB['unregistered_both']
    ax.text(0.03, 0.97, f"Paired samples: N = {SB['paired_N']} of {SB['N_total']}\nMean RMSD: {SB['mean_before']:.3f} → {SB['mean_after']:.3f} Å\nRelative reduction: {100*SB['relative_reduction']:.1f}%\nNot paired (unregistered): {nn}",
            transform=ax.transAxes, va='top', fontsize=fs, linespacing=1.25, bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
    ax.text(0.112, 0.012, '0.1 Å', fontsize=fs - 0.5, color=TXT, va='center', rotation=90)
    h = [Line2D([], [], marker='o', ls='', color=c_, markersize=4) for c_ in (C['green'], C['red'], C['grey'])]
    ax.legend(h, [f"Improved ({SB['improved']}), green region", f"Worse ({SB['worsened']}), red region", f"Unchanged ({SB['unchanged']})"], loc='lower right',
              handletextpad=0.1, fontsize=fs - 0.5, frameon=True, framealpha=0.85, edgecolor='none', facecolor='white')
    ax.set_title('LightGBM ranking: paired Validation samples', loc='left')

CATS = ['Image fitting', 'Forward STEM consistency', 'Crystallographic priors', 'Layer chemistry', 'Out-of-plane geometry', 'Physics-based ranking']
CATC = dict(zip(CATS, [C['blue'], C['aqua'], C['violet'], C['yellow'], C['orange'], C['magenta']]))
def draw_c(ax, F, n=15, compact=False):
    g = F.head(n).iloc[::-1]
    ax.barh(range(len(g)), g.normalised_gain_share_of_all_55, color=[CATC[c] for c in g.category], height=0.68)
    lab = [f'{p}' if compact else f'{p}  [{f}]' for p, f in zip(g.physical_name, g.feature)]
    ax.set_yticks(range(len(g)), lab, fontsize=plt.rcParams['font.size'] - (2 if not compact else 1.5)); ax.grid(axis='y', visible=False)
    for i, val in enumerate(g.normalised_gain_share_of_all_55): ax.text(val + 0.002, i, f'{val:.3f}', va='center', fontsize=plt.rcParams['font.size'] - 2.5, color=TXT2)
    ax.set_xlabel('Normalised gain importance (share of total, 55 features)'); ax.set_xlim(0, g.normalised_gain_share_of_all_55.max()*1.18)
    present = [c for c in CATS if c in set(g.category)]
    ax.legend([Patch(color=CATC[c]) for c in present], present, loc='lower right', fontsize=plt.rcParams['font.size'] - 2, handlelength=1, borderaxespad=0.1)
    ax.set_title(f'Frozen LightGBM 2209: top {n} features (gain)', loc='left')

def struct_xy(ax, D, k, ms):
    g = D[D.structure == k]; r = g.iloc[0]; a1 = np.array([r.a1x, r.a1y]); a2 = np.array([r.a2x, r.a2y])
    for i in range(2):
        for j in range(2):
            s = g.sort_values('z_centred_A')
            P = s[['x_A', 'y_A']].to_numpy() + i*a1 + j*a2
            ax.scatter(P[:, 0], P[:, 1], s=ms, c=[EL[e] for e in s.element], edgecolors='white', linewidths=0.5, zorder=3)
    cell = np.array([[0, 0], a1, a1 + a2, a2, [0, 0]]); ax.plot(cell[:, 0], cell[:, 1], color=TXT2, lw=0.6)
    xx = np.r_[g.x_A + 0, g.x_A + a1[0] + a2[0], g.x_A + a2[0], g.x_A + a1[0], cell[:, 0]]; yy = np.r_[g.y_A, g.y_A + a1[1] + a2[1], g.y_A + a2[1], g.y_A + a1[1], cell[:, 1]]
    ax.set_xlim(xx.min() - 0.6, xx.max() + 0.6); ax.set_ylim(yy.min() - 0.6, yy.max() + 0.6)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
def struct_side(ax, D, k, ms, zlim):
    g = D[D.structure == k]; r = g.iloc[0]; a2y = r.a2y
    for j in range(3):
        ax.scatter(g.y_A + j*a2y, g.z_centred_A, s=ms, c=[EL[e] for e in g.element], edgecolors='white', linewidths=0.5, zorder=3)
    ax.set_ylim(*zlim); ax.set_xticks([]); ax.grid(axis='x', visible=False); ax.spines['bottom'].set_visible(False)
def draw_layers(ax, Lz, compact=False):
    ks = ['Ground truth', 'Before ML (B3 rank 1 + H3)', 'After ML (LightGBM pick, B3 rank 2)']; xs = [0, 1, 2]
    for _, r in Lz.iterrows():
        ax.plot(xs, [r[k] for k in ks], color=GRID, lw=0.8, zorder=1)
        ax.scatter(xs, [r[k] for k in ks], s=26 if not compact else 16, color=EL[r.element], edgecolors='white', linewidths=0.5, zorder=3)
    ti = Lz[(Lz.element == 'Ti') & (Lz['Ground truth'] > 1)].iloc[0]
    fs = plt.rcParams['font.size'] - 2
    for x_, k, cc in [(1, ks[1], C['red']), (2, ks[2], C['green'])]:
        ax.annotate(f"{ti[k] - ti['Ground truth']:+.2f}", (x_, ti[k]), xytext=(7, 0), textcoords='offset points', ha='left', va='center', fontsize=fs, color=cc)
        ax.annotate(f"{-(ti[k] - ti['Ground truth']):+.2f}", (x_, -ti[k]), xytext=(7, 0), textcoords='offset points', ha='left', va='center', fontsize=fs, color=cc)
    ax.text(0.5, 1.0, 'Δz of outer Ti layers vs. truth (Å)', transform=ax.transAxes, ha='center', va='bottom', fontsize=fs, color=TXT2)
    ax.set_xticks(xs, ['Truth', 'Before', 'After'], rotation=35); ax.set_xlim(-0.5, 2.8); ax.set_ylabel('Atomic height z (Å, centred)')
    ax.grid(axis='x', visible=False)
def el_legend(ax, loc='upper center', anchor=(0.5, -0.02), ncol=3):
    ax.legend([Line2D([], [], marker='o', ls='', markerfacecolor=EL[e], markeredgecolor='white', markersize=6) for e in EL], list(EL), loc=loc, bbox_to_anchor=anchor, ncol=ncol,
              fontsize=plt.rcParams['font.size'] - 1.5, handletextpad=0.1, columnspacing=0.8)

def draw_d(fig, ss, D, Lz, Top, v, compact=False):
    ks = ['Ground truth', 'Before ML (B3 rank 1 + H3)', 'After ML (LightGBM pick, B3 rank 2)']
    rms = {ks[0]: None, ks[1]: Top[Top.B3_rank == 1].rms.iloc[0], ks[2]: Top[Top.B3_rank == 2].rms.iloc[0]}
    short = {ks[0]: 'Ground truth', ks[1]: 'Before ML\nB3 rank 1 + H3', ks[2]: 'After ML\nLightGBM pick (rank 2)'}
    zall = D.z_centred_A; zlim = (zall.min() - 0.7, zall.max() + 0.7)
    if compact:
        gs = GridSpecFromSubplotSpec(1, 1, subplot_spec=ss); ax = fig.add_subplot(gs[0]); draw_layers(ax, Lz, True)
        ax.set_title(f"Validation #110 (F$_2$N$_2$Ti$_3$): RMSD {rms[ks[1]]:.3f} → {rms[ks[2]]:.3f} Å", loc='left'); el_legend(ax, 'lower center', (0.5, 0.0)); return ax
    gs = GridSpecFromSubplotSpec(2, 5, subplot_spec=ss, width_ratios=[1.3, 1.05, 1, 1, 1], height_ratios=[1, 1.1], wspace=0.75, hspace=0.12)
    a0 = fig.add_subplot(gs[:, 0]); im = np.asarray(Image.open(str(SRC['val_image']).format(110)).convert('L'))
    a0.imshow(im, cmap='gray'); a0.set_xticks([]); a0.set_yticks([]); a0.grid(False); a0.set_title('Validation #110, F$_2$N$_2$Ti$_3$\nsimulated STEM image (input)', fontsize=plt.rcParams['font.size'] - 1)
    for sp in a0.spines.values(): sp.set_visible(False)
    first = None
    for j, k in enumerate(ks):
        ax = fig.add_subplot(gs[0, j + 2]); struct_xy(ax, D, k, 16); ax.set_title(short[k] + ('\n' if rms[k] is None else f'\nRMSD {rms[k]:.3f} Å'), fontsize=plt.rcParams['font.size'] - 1)
        bx = fig.add_subplot(gs[1, j + 2]); struct_side(bx, D, k, 18, zlim)
        if j == 0: bx.set_ylabel('side view along a\nz (Å, centred)'); ax.set_ylabel('top view'); first = bx
        else: bx.set_yticklabels([])
    lx = fig.add_subplot(gs[:, 1]); draw_layers(lx, Lz)
    el_legend(first, 'upper left', (0.0, -0.02), ncol=3)
    return a0

# ---------------- figures ----------------
def caption_text(SA, SB, F, Lz, Top):
    sh = SA.set_index(['quantity', 'model'])
    ti = Lz[(Lz.element == 'Ti') & (Lz['Ground truth'] > 1)].iloc[0]
    return f"""# Figure_ML_Performance — Machine Learning Enhancement of Physics-Guided Crystal Reconstruction

**(a) ExtraTrees out-of-plane model (H3).** Internal Validation split (473 structures, formula-grouped; reused during development, so not an independent test). Predicted vs. true slab thickness h and lattice parameter c. Grey: B3 top-1 candidates with template heights and a fixed 15 Å vacuum (before H3). Blue: the same candidates with H3 heights (c = h + v). Dashed line: y = x. h is defined as c minus the largest vacuum gap along c (the definition used to train H3). c MAE {sh.loc[('c','B3'),'MAE']:.3f} → {sh.loc[('c','B3H3'),'MAE']:.3f} Å; h MAE {sh.loc[('h','B3'),'MAE']:.3f} → {sh.loc[('h','B3H3'),'MAE']:.3f} Å (N = 473).

**(b) Learned candidate ranking (LightGBM 2209).** Per-sample local Cartesian RMSD before (B3 + H3, physics rank 1) and after (B3 + H3 + LightGBM pick from the Top-10). Only the {SB['paired_N']} of {SB['N_total']} Validation structures registered by both models are shown, on log axes; {SB['LightGBM_only_registered']} are registered only after ranking, {SB['unregistered_B3H3_only_registered']} only before and {SB['unregistered_both']} in neither. Dashed: y = x; dotted: 0.1 Å. Green region/points: improved; red: worse; grey: unchanged (|Δ| ≤ 10⁻⁶ Å, same structure picked). Mean {SB['mean_before']:.3f} → {SB['mean_after']:.3f} Å ({100*SB['relative_reduction']:.1f}% reduction; paired subset only, not all 473); {SB['improved']} improved, {SB['worsened']} worse, {SB['unchanged']} unchanged; {SB['crossed_below_0p1']} cross below 0.1 Å and {SB['crossed_above_0p1']} cross above. Strict hits over all 473: {SB['strict_hits_B3H3_of_473']} → {SB['strict_hits_LightGBM_of_473']}.

**(c) Feature importance of the frozen LightGBM 2209 booster.** Top 15 of 55 features by split gain, normalised to the total gain of all 55 features; colour = physical category; programme variable names in brackets. "vs. rank-1" and "vs. best in Top-10" are within-image differences. B3_rank and rank_in are the same quantity entered twice. Gain importance reflects how the trees use a feature; it is **not** a causal effect and is affected by correlated features.

**(d) Representative Validation case #110 (F₂N₂Ti₃, 7 atoms).** Dataset image, ground truth, prediction before learned ranking (B3 rank 1 + H3) and after (LightGBM pick = B3 rank 2), in top view (each cell rotated so a₁ is horizontal; atoms drawn bottom to top) and side view along a. Composition, layer sequence (F–Ti–N–Ti–N–Ti–F) and in-plane sites are the same in both predictions, and neither reproduces the true Wyckoff-role assignment. What the ranking changed is the **out-of-plane geometry**: the outer Ti layers lie at ±{ti['Before ML (B3 rank 1 + H3)']:.2f} Å before vs. ±{ti['After ML (LightGBM pick, B3 rank 2)']:.2f} Å after (truth ±{ti['Ground truth']:.2f} Å). Out-of-plane RMS error falls from {Top[Top.B3_rank==1].dz.iloc[0]:.3f} to {Top[Top.B3_rank==2].dz.iloc[0]:.3f} Å, in-plane error rises slightly from {Top[Top.B3_rank==1].xy.iloc[0]:.3f} to {Top[Top.B3_rank==2].xy.iloc[0]:.3f} Å, and the F layers move slightly further from the truth. Cartesian RMSD {Top[Top.B3_rank==1].rms.iloc[0]:.3f} → {Top[Top.B3_rank==2].rms.iloc[0]:.3f} Å. The layer-height plot matches atoms by element and z order (display only); RMSD values come from the frozen Cartesian scorer. This case was chosen to illustrate a success and is not representative of all samples (see b).

All structures are real dataset or model-output coordinates; no official-test data are used. Cartesian RMSD is the local metric (frozen `cartesian.py`), not the dimensionless JARVIS StructureMatcher distance.
"""

def main():
    A, SA, B, SB, F, D, Lz, Top, E8, S8, v = build()
    # main (double-column, ~180 mm)
    setstyle(7)
    fig = plt.figure(figsize=(7.2, 8.6)); G = fig.add_gridspec(3, 3, height_ratios=[1.05, 0.95, 1.0], hspace=0.5, wspace=0.5)
    a1, a2 = fig.add_subplot(G[0, 0]), fig.add_subplot(G[0, 1]); draw_a([a1, a2], A, SA)
    b = fig.add_subplot(G[0, 2]); draw_b(b, B, SB)
    c = fig.add_subplot(G[1, :].subgridspec(1, 2, width_ratios=[0.3, 1])[1]); draw_c(c, F)
    d0 = draw_d(fig, G[2, :], D, Lz, Top, v)
    for ax_, l_ in [(a1, 'a'), (b, 'b'), (c, 'c'), (d0, 'd')]:
        p_ = ax_.get_position(); fig.text(0.02 if l_ in 'acd' else p_.x0 - 0.075, p_.y1 + 0.025, l_, fontsize=10, fontweight='bold', va='bottom')
    fig.suptitle('Machine Learning Enhancement of Physics-Guided Crystal Reconstruction', fontsize=9, fontweight='bold', y=0.925)
    save(fig, OUT/'Figure_ML_Performance')
    # compact (two-page report; full text width, about half a page high)
    setstyle(6.5)
    fig = plt.figure(figsize=(7.2, 4.9)); G = fig.add_gridspec(2, 3, height_ratios=[1, 0.85], hspace=0.55, wspace=0.55)
    a = fig.add_subplot(G[0, 0]); _a_single(a, A, SA, 'c')
    b = fig.add_subplot(G[0, 1]); draw_b(b, B, SB, True); b.set_title('LightGBM ranking (paired)', loc='left')
    d = fig.add_subplot(G[0, 2]); draw_layers(d, Lz, True); el_legend(d, 'center left', (1.0, 0.5), ncol=1)
    d.set_title(f"Validation #110 (F$_2$N$_2$Ti$_3$)\nRMSD {Top[Top.B3_rank==1].rms.iloc[0]:.3f} → {Top[Top.B3_rank==2].rms.iloc[0]:.3f} Å", loc='left')
    c = fig.add_subplot(G[1, :].subgridspec(1, 2, width_ratios=[0.42, 1])[1]); draw_c(c, F, n=10, compact=True); c.set_title('Frozen LightGBM 2209: top 10 features', loc='left')
    for ax_, l_ in [(a, 'a'), (b, 'b'), (d, 'd'), (c, 'c')]:
        p_ = ax_.get_position(); fig.text(0.01 if l_ in 'ac' else p_.x0 - 0.07, p_.y1 + 0.045, l_, fontsize=9, fontweight='bold', va='bottom')
    save(fig, OUT/'Figure_ML_Performance_compact_report')
    # widescreen 16:9 slides
    setstyle(11)
    fig = plt.figure(figsize=(13.33, 7.5)); G = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.5, wspace=0.45, top=0.88)
    a1, a2 = fig.add_subplot(G[0, 0]), fig.add_subplot(G[0, 1]); draw_a([a1, a2], A, SA)
    b = fig.add_subplot(G[0, 2]); draw_b(b, B, SB)
    R2 = G[1, :].subgridspec(1, 4, width_ratios=[0.55, 1.05, 0.6, 0.5], wspace=0.3)
    c = fig.add_subplot(R2[1]); draw_c(c, F, n=10, compact=True)
    im = np.asarray(Image.open(str(SRC['val_image']).format(110)).convert('L'))
    di = fig.add_subplot(R2[2]); di.imshow(im, cmap='gray'); di.set_xticks([]); di.set_yticks([]); di.grid(False); [sp.set_visible(False) for sp in di.spines.values()]
    di.set_title('Validation #110 (F$_2$N$_2$Ti$_3$)\ninput image', loc='left')
    dl = fig.add_subplot(R2[3]); draw_layers(dl, Lz); el_legend(dl, 'center left', (1.0, 0.5), ncol=1)
    dl.set_title(f"RMSD {Top[Top.B3_rank==1].rms.iloc[0]:.3f} → {Top[Top.B3_rank==2].rms.iloc[0]:.3f} Å\n", loc='left')
    for ax_, l_ in [(a1, 'a'), (b, 'b'), (c, 'c'), (di, 'd')]:
        p_ = ax_.get_position(); fig.text(0.01 if l_ in 'ac' else p_.x0 - (0.05 if l_ == 'b' else 0.012), p_.y1 + (0.04 if l_ != 'd' else 0.075), l_, fontsize=16, fontweight='bold', va='bottom')
    fig.suptitle('Machine Learning Enhancement of Physics-Guided Crystal Reconstruction', fontsize=16, fontweight='bold', y=0.98)
    save(fig, OUT/'Figure_ML_Performance_16x9_slides', dpi=300)
    # individual panels
    setstyle(8)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3), gridspec_kw=dict(wspace=0.35)); draw_a(ax, A, SA); save(fig, PN/'panel_a_ExtraTrees_H3')
    fig, ax = plt.subplots(figsize=(3.8, 3.8)); draw_b(ax, B, SB); save(fig, PN/'panel_b_LightGBM_paired')
    fig, ax = plt.subplots(figsize=(5.6, 3.8)); draw_c(ax, F); save(fig, PN/'panel_c_feature_importance')
    fig = plt.figure(figsize=(7.0, 3.8)); draw_d(fig, fig.add_gridspec(1, 1)[0], D, Lz, Top, v); save(fig, PN/'panel_d_val110_before_after')
    # backups
    P = B[B.registration == 'both']
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for col, lab, cc in [('rmsd_B3H3', 'Before (B3 + H3)', C['grey']), ('rmsd_LightGBM', 'After (+ LightGBM)', C['blue'])]:
        x = np.sort(P[col].to_numpy()); ax.step(x, np.arange(1, len(x) + 1)/len(x), where='post', color=cc, lw=1.6, label=f'{lab}: median {np.median(x):.3f} Å')
    ax.axvline(.1, color=TXT, lw=0.7, ls=':'); ax.set_xscale('log'); ax.set_xlabel('Cartesian RMSD (Å)'); ax.set_ylabel(f'Cumulative fraction of paired samples (N = {len(P)})')
    ax.legend(loc='upper left'); ax.set_title('Validation, paired subset (backup)', loc='left'); save(fig, BK/'backup_validation_paired_CDF', 300)
    fig, ax = plt.subplots(figsize=(4.2, 3.2)); t = Top.copy()
    reg = t.rms.notna(); ax.scatter(t.picker_score[reg], t.rms[reg], s=28, color=C['blue'], zorder=3)
    for _, r in t[reg].iterrows(): ax.annotate(f"rank {int(r.B3_rank)}", (r.picker_score, r.rms), xytext=(4, 2), textcoords='offset points', fontsize=7)
    for _, r in t[~reg].iterrows(): ax.axvline(r.picker_score, color=C['grey'], lw=0.6, ls='--')
    ax.axhline(.1, color=TXT, lw=0.7, ls=':'); ax.set_xlabel('LightGBM 2209 score'); ax.set_ylabel('Cartesian RMSD to truth (Å)')
    ax.text(0.02, 0.97, f"Validation #110, Top-10\ndashed: {int((~reg).sum())} unregistered candidates", transform=ax.transAxes, va='top', fontsize=7, color=TXT2)
    ax.set_title('Score vs. error (backup)', loc='left'); save(fig, BK/'backup_val110_top10_score_vs_rmsd', 300)
    # additional: Training 800 strict OOF
    setstyle(8)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw=dict(width_ratios=[1.2, 1.2, 0.9], wspace=0.4))
    mods = [('rmsd_B3_rank1', 'Physics rank 1 (B3)', C['grey']), ('rmsd_LightGBM_OOF', 'LightGBM OOF', C['blue'])]
    bins = np.logspace(np.log10(5e-4), np.log10(5), 36)
    for col, lab, cc in mods:
        x = E8[col].dropna(); ax[0].hist(x.clip(5e-4), bins=bins, histtype='step', lw=1.6, color=cc, label=lab)
        xs = np.sort(x.to_numpy()); ax[1].step(xs, np.arange(1, len(xs) + 1)/len(E8), where='post', color=cc, lw=1.6, label=lab)
    for a in ax[:2]: a.set_xscale('log'); a.axvline(.1, color=TXT, lw=0.7, ls=':'); a.set_xlabel('Cartesian RMSD (Å)')
    ax[0].set_ylabel('Structures (registered)'); ax[0].legend(loc='upper left'); ax[0].set_title('RMSD distribution', loc='left')
    ax[1].set_ylabel('Cumulative fraction of all 800\n(unregistered never reach the curve)'); ax[1].set_title('Cumulative distribution', loc='left')
    s = S8.set_index('model'); y = np.arange(2)
    for i, (k, cc) in enumerate(zip(s.index, [C['grey'], C['blue']])):
        r = s.loc[k]; ax[2].plot([r.q25, r.q75], [i, i], color=cc, lw=5, solid_capstyle='butt'); ax[2].plot(r['median'], i, 'o', color='white', mec=TXT, ms=6)
        ax[2].text(1.4, i, f"median {r['median']:.3f} Å\nIQR {r.q25:.3f}–{r.q75:.3f}\nstrict hits {int(r.strict_hits)}/800\nunregistered {int(r.unregistered)}", va='center', fontsize=7)
    ax[2].set_xscale('log'); ax[2].set_ylim(-0.7, 1.7); ax[2].set_yticks(y, ['Physics\nrank 1', 'LightGBM\nOOF']); ax[2].set_xlim(5e-3, 30); ax[2].axvline(.1, color=TXT, lw=0.7, ls=':')
    ax[2].set_xlabel('RMSD (Å), median and IQR'); ax[2].grid(axis='y', visible=False); ax[2].set_title('Summary', loc='left')
    fig.suptitle('Training 800, strict out-of-fold (formula folds): separate experiment, not the Validation 473 set', fontsize=9, y=1.03)
    save(fig, OUT/'Figure_ML_Training800_OOF_error_distribution', 600)
    (OUT/'Figure_ML_Performance_caption.md').write_text(caption_text(SA, SB, F, Lz, Top))
    print(SA.to_string()); print(pd.Series(SB).to_string()); print(S8.to_string()); print(Lz.to_string())

def _a_single(ax, A, SA, q):
    t = A[f'{q}_true']; lo = min(t.min(), A[f'{q}_B3'].min(), A[f'{q}_B3H3'].min()); hi = max(t.max(), A[f'{q}_B3'].max(), A[f'{q}_B3H3'].max())
    ax.plot([lo, hi], [lo, hi], color=TXT2, lw=0.8, ls='--')
    ax.scatter(t, A[f'{q}_B3'], s=3, color=C['grey'], alpha=.55, lw=0, label='Before H3'); ax.scatter(t, A[f'{q}_B3H3'], s=3, color=C['blue'], alpha=.75, lw=0, label='With H3')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal', adjustable='box'); ax.set_xlabel(f'True {q} (Å)'); ax.set_ylabel(f'Predicted {q} (Å)')
    s0 = SA[(SA.quantity == q) & (SA.model == 'B3')].iloc[0]; s1 = SA[(SA.quantity == q) & (SA.model == 'B3H3')].iloc[0]
    ax.text(0.03, 0.97, f"N = {int(s1.n)}\nMAE {s0.MAE:.3f} → {s1.MAE:.3f} Å\nR² {s0.R2:.2f} → {s1.R2:.2f}", transform=ax.transAxes, va='top', fontsize=plt.rcParams['font.size'] - 1.5)
    ax.legend(loc='lower right', markerscale=2.5, fontsize=plt.rcParams['font.size'] - 1.5, handletextpad=0.1); ax.set_title(f'H3: lattice c (Validation)', loc='left')

if __name__ == '__main__':
    main()
