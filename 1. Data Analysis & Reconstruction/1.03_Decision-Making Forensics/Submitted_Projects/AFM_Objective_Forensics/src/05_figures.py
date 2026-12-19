"""Four figures. Every number comes from results/*.json or results/features.npz."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)
F = C.USED_FEATURES
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})
BLUE, ORANGE, GREY, RED = '#2b6cb0', '#dd6b20', '#718096', '#c53030'

fit = json.load(open(os.path.join(RES, 'fit_real.json')))
con = json.load(open(os.path.join(RES, 'consistency.json')))
hist = json.load(open(os.path.join(RES, 'history_null.json')))
ctl = json.load(open(os.path.join(RES, 'controls.json')))
d = np.load(os.path.join(RES, 'features.npz'))

PRETTY = {'mean': 'mean amplitude', 'std': 'amplitude spread', 'grad_energy': 'gradient energy',
          'entropy': 'entropy', 'anisotropy': 'anisotropy', 'center_surround': 'centre - surround',
          'skew': 'skewness', 'slot_index': 'slot index', 'slot_center': '|slot - 9.5|',
          'dist_prev': 'distance to last pick', 'dist_min_hist': 'distance to nearest past pick',
          'dist_center': 'distance to image centre'}

# ---- Figure 1: the fitted preference function -------------------------------
w = np.array(fit['pooled_gpt_fit']['w_unpen'])
lo = np.array(fit['pooled_gpt_fit']['lo']); hi = np.array(fit['pooled_gpt_fit']['hi'])
dll = fit['splits']['S1_train_gpt01_test_gpt2']['delta_ll_per_feature']
o = np.argsort(w)
fig, ax = plt.subplots(1, 2, figsize=(8.8, 5.5), gridspec_kw={'width_ratios': [1.35, 1]})
yy = np.arange(len(F))
sig = [(lo[i] > 0) or (hi[i] < 0) for i in o]
ax[0].barh(yy, w[o], color=[ORANGE if s else GREY for s in sig], height=0.65)
ax[0].errorbar(w[o], yy, xerr=[w[o] - lo[o], hi[o] - w[o]], fmt='none', ecolor='k', lw=1, capsize=2)
ax[0].axvline(0, color='k', lw=0.8)
ax[0].set_yticks(yy); ax[0].set_yticklabels([PRETTY[F[i]] for i in o])
ax[0].set_xlabel('weight in the fitted utility (per SD of the feature)', fontsize=8)
ax[0].set_title('Preference function fitted to 300 GPT decisions\n'
                '(95% bootstrap intervals; orange = interval excludes 0)', fontsize=9)
dv = np.array([dll[F[i]] for i in o])
ax[1].barh(yy, dv, color=[BLUE if v > 0 else GREY for v in dv], height=0.65)
ax[1].axvline(0, color='k', lw=0.8); ax[1].set_yticks(yy); ax[1].set_yticklabels([])
ax[1].set_xlabel('held-out log-likelihood lost if dropped (nats, n=100)', fontsize=8)
ax[1].set_title('Contribution out of sample', fontsize=9)
fig.savefig(os.path.join(FIG, 'fig1_preference_function.png')); plt.close(fig)

# ---- Figure 2: out-of-sample accuracy vs baselines ---------------------------
s1 = fit['splits']['S1_train_gpt01_test_gpt2']
s2 = fit['splits']['S2_within_run_70_30']
s4 = fit['splits']['S4_leave_one_run_out']
wr = json.load(open(os.path.join(RES, 'within_run.json')))
cv_all = float(np.mean([wr['per_run'][g]['all12']['cv_acc'] for g in wr['per_run']]))
cv_con = float(np.mean([wr['per_run'][g]['content10']['cv_acc'] for g in wr['per_run']]))
GREEN = '#2f855a'
rows = [
    ('all 12 features, within run (CV, n=100 per run)', cv_all, (np.nan, np.nan), GREEN),
    ('content only, within run (CV, n=100 per run)', cv_con, (np.nan, np.nan), GREEN),
    ('selected utility, last 30 of each run (n=90)', s2['pooled_acc_selected'], s2['pooled_ci_selected'], GREEN),
    ('selected utility, unseen run and menus (n=100)', s1['acc_selected'], s1['acc_selected_ci'], ORANGE),
    ('nearest past pick, unseen run (n=100)', s1['baseline_single_feature']['acc'],
     s1['baseline_single_feature']['acc_ci'], ORANGE),
    ('full 12-feature utility, unseen run (n=100)', s1['acc_top1'], s1['acc_top1_ci'], ORANGE),
    ('selected utility, leave-one-run-out (n=300)', s4['pooled_acc_selected'], s4['pooled_ci_selected'], ORANGE),
    ('image content only, unseen run (n=100)', s1['model_patch_only'], (np.nan, np.nan), GREY),
    ('slot index only, unseen run (n=100)', s1['baseline_slot_only'], (np.nan, np.nan), GREY),
    ('random choice (1 in 20)', 0.05, (np.nan, np.nan), GREY),
]
fig, ax = plt.subplots(figsize=(8.0, 5.0))
yy = np.arange(len(rows))[::-1]
ax.barh(yy, [r[1] for r in rows], color=[r[3] for r in rows], height=0.62)
for i, r in enumerate(rows):
    if not np.isnan(r[2][0]):
        ax.errorbar(r[1], yy[i], xerr=[[r[1] - r[2][0]], [r[2][1] - r[1]]], fmt='none',
                    ecolor='k', lw=1, capsize=3)
    ax.text(max(r[1], r[2][1] if not np.isnan(r[2][1]) else r[1]) + 0.012, yy[i],
            '%.0f%%' % (100 * r[1]), va='center', fontsize=8)
ax.axvline(0.05, color='k', lw=0.8, ls=':')
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.set_xlabel('top-1 accuracy on held-out decisions (20 candidates per decision)')
ax.set_xlim(0, 0.56)
ceil = con['T2_ceiling']
ax.set_title('Green: inside one run. Orange: across runs. Two runs given identical\n'
             'menus agree %d of 100, where chance gives 5.' % ceil['agreement_same_choice'],
             fontsize=9.5)
fig.savefig(os.path.join(FIG, 'fig2_accuracy_vs_baselines.png')); plt.close(fig)

# ---- Figure 3: controls ------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(9.6, 6.0))
pw = np.array(ctl['plant_w'])
b1 = ctl['results']['P1_beta1']
wl = np.array(b1['w_last']); ll_ = np.array(b1['lo_last']); hh = np.array(b1['hi_last'])
k = np.arange(len(F))
ax[0].errorbar(pw, wl, yerr=[wl - ll_, hh - wl], fmt='o', color=BLUE, ms=4, lw=1, capsize=2)
lim = [min(pw.min(), ll_.min()) - 0.3, max(pw.max(), hh.max()) + 0.3]
ax[0].plot(lim, lim, 'k--', lw=0.8); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel('planted weight'); ax[0].set_ylabel('recovered weight')
ax[0].set_title('Plant recovered (noisy level,\nmean %.1f/12 features inside 95%% interval)'
                % b1['mean_inside'], fontsize=8.5)
labels = ['plant\nb=1', 'plant\nb=3', 'plant\nb=10', 'coin\nflips', 'permuted\nsteps', 'shuffled\nmenus']
vals = [np.mean(ctl['results']['P1_beta1']['acc']), np.mean(ctl['results']['P1_beta3']['acc']),
        np.mean(ctl['results']['P1_beta10']['acc']), ctl['results']['N1_coin_flip']['acc'],
        ctl['results']['N2_step_permutation']['acc'], ctl['results']['C1_misalignment']['acc']]
cols = [BLUE, BLUE, BLUE, RED, RED, RED]
ax[1].bar(np.arange(6), vals, color=cols, width=0.62)
ax[1].axhline(0.05, color='k', ls=':', lw=0.9)
ax[1].set_xticks(np.arange(6)); ax[1].set_xticklabels(labels, fontsize=6.8)
ax[1].set_ylabel('held-out top-1 accuracy')
ax[1].set_title('Plants recovered, nulls stay at chance', fontsize=8.5)
sims = ['simulated_decision_trace_%d' % i for i in range(7)]
acc = [fit['simulated'][s]['acc_top1'] for s in sims]
ci = [fit['simulated'][s]['acc_top1_ci'] for s in sims]
top = [F[int(np.argmax(np.abs(fit['simulated'][s]['w'])))] for s in sims]
sgn = [np.sign(np.array(fit['simulated'][s]['w'])[int(np.argmax(np.abs(fit['simulated'][s]['w'])))]) for s in sims]
ax[2].bar(np.arange(7), acc, color=ORANGE, width=0.62)
ax[2].errorbar(np.arange(7), acc, yerr=[[a - c[0] for a, c in zip(acc, ci)],
                                        [c[1] - a for a, c in zip(acc, ci)]],
               fmt='none', ecolor='k', lw=1, capsize=2)
for i, (t, s_) in enumerate(zip(top, sgn)):
    ax[2].text(i, 0.03, ('+' if s_ > 0 else '-') + PRETTY[t], rotation=90, fontsize=6.5, ha='center', color='w')
ax[2].axhline(0.05, color='k', ls=':', lw=0.9)
ax[2].set_xticks(np.arange(7)); ax[2].set_xticklabels(['sim %d' % i for i in range(7)], fontsize=7.5)
ax[2].set_ylabel('held-out top-1 accuracy (n=30)')
ax[2].set_title('Organisers\' simulated agents: all 7 above\nchance, 3 of 7 at 83% or better', fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig3_controls.png')); plt.close(fig)

# ---- Figure 4: the same menu, two runs, two answers ---------------------------
img = C.load_image(os.path.join(ROOT, 'data', 'data'))
p0 = d['gpt_decision_trace_0_pos']; y0 = d['gpt_decision_trace_0_y']; y1 = d['gpt_decision_trace_1_y']
fig = plt.figure(figsize=(9.6, 6.0))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.25, 1.0], wspace=0.3, hspace=0.25)
for k_, step in enumerate([0, 1]):
    axk = fig.add_subplot(gs[0, k_])
    axk.imshow(img, cmap='gray', origin='lower')
    axk.scatter(p0[step][:, 1], p0[step][:, 0], s=18, facecolors='none', edgecolors='#38a169', lw=1.0,
                label='20 candidates offered')
    axk.scatter(p0[step][y0[step], 1], p0[step][y0[step], 0], s=70, marker='o', facecolors='none',
                edgecolors=BLUE, lw=2, label='run 1 chose')
    axk.scatter(p0[step][y1[step], 1], p0[step][y1[step], 0], s=70, marker='s', facecolors='none',
                edgecolors=RED, lw=2, label='run 2 chose')
    axk.set_title('decision step %d (identical menu)' % (step + 1), fontsize=8.5)
    axk.set_xticks([]); axk.set_yticks([])
    if k_ == 0:
        axk.legend(fontsize=6.5, loc='lower left', framealpha=0.85)
axk = fig.add_subplot(gs[1, 0])
agree = (y0 == y1).astype(int)
axk.bar([0, 1], [int(agree.sum()), int((1 - agree).sum())], color=[BLUE, RED], width=0.6)
axk.set_xticks([0, 1]); axk.set_xticklabels(['same\npatch', 'different\npatch'], fontsize=8)
axk.set_ylabel('menus out of 100', fontsize=8)
for i, v in enumerate([int(agree.sum()), int((1 - agree).sum())]):
    axk.text(i, v + 1, str(v), ha='center', fontsize=9)
axk.set_title('Two runs, the same 100 menus', fontsize=8.5)
ax5 = fig.add_subplot(gs[1, 1])
hn = hist['nearest_past_pick_rule']; pv = hist['past_vs_future']
own = sum(hn[g]['own_history_rule_hits'] for g in hn); own_n = 300
past = sum(pv[k]['past_hits'] for k in pv if k.endswith('k100'))
fut = sum(pv[k]['future_hits'] for k in pv if k.endswith('k100'))
pf_n = sum(pv[k]['n'] for k in pv if k.endswith('k100'))
foreign = sum(hn[g][k] for g in hn for k in hn[g] if k.startswith('foreign_history') and k.endswith('hits'))
rnd = np.mean([hn[g]['random_history_hits_mean'] for g in hn]) / 100.0
vals = [past / pf_n, fut / pf_n, foreign / 200.0, rnd]
ns = ['n=%d' % pf_n, 'n=%d' % pf_n, 'n=200', 'n=300']
ax5.bar(range(4), vals, color=[ORANGE, ORANGE, GREY, GREY], width=0.62)
for i, v in enumerate(vals):
    ax5.text(i, v + 0.008, '%.0f%%' % (100 * v), ha='center', fontsize=8)
    ax5.text(i, 0.005, ns[i], ha='center', fontsize=6, color='w')
ax5.axhline(0.05, color='k', ls=':', lw=0.9)
ax5.set_xticks(range(4))
ax5.set_xticklabels(['its own\nearlier picks', 'its own\nlater picks', "another\nrun's picks",
                     'random\npoints'], fontsize=7.0)
ax5.set_ylabel('choices predicted by\n"go nearest to one of these"', fontsize=8)
ax5.set_title('Clustering, not path-following:\nlater picks predict as well as earlier ones', fontsize=8)
fig.suptitle('The same offer, a different answer: each run keeps to its own part of the image',
             fontsize=9.5)
fig.savefig(os.path.join(FIG, 'fig4_same_menu_two_answers.png')); plt.close(fig)
print('figures written')
