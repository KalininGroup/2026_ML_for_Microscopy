"""Fit the conditional-logit preference function to the recorded traces and
test it out of sample against the baselines."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clogit as CL
import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
F = C.USED_FEATURES
GPT = ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2']
SIM = ['simulated_decision_trace_%d' % i for i in range(7)]


def evaluate(Xtr, ytr, Xte, yte, n_boot=400, seed=0, tag=''):
    Xtrz, (Xtez,) = CL.standardise(Xtr, [Xte])
    lam, cvll = CL.pick_lambda(Xtrz, ytr)
    w = CL.fit(Xtrz, ytr, lam)
    # intervals from a near-unpenalised refit (penalty shrinks magnitudes)
    B = CL.bootstrap_weights(Xtrz, ytr, 0.03, n_boot=n_boot, seed=seed)
    w_inf = CL.fit(Xtrz, ytr, 0.03)
    lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
    n = len(yte)
    acc1 = CL.accuracy(w, Xtez, yte); acc3 = CL.accuracy(w, Xtez, yte, 3)
    ll = CL.loglik(w, Xtez, yte); ll0 = n * np.log(1 / Xte.shape[1])
    # Selected model: features and penalty chosen by 5-fold CV top-1 accuracy on
    # the TRAINING decisions (the full 12-feature fit maximises likelihood, which
    # is not the metric we report, and it loses to its own dominant feature).
    sel, sel_lam, sel_cv, trail = CL.forward_select(Xtrz, ytr)
    w_sel = CL.fit(Xtrz[:, :, sel], ytr, sel_lam)
    acc_sel = CL.accuracy(w_sel, Xtez[:, :, sel], yte)
    bf, bs, bh = CL.best_single_feature(Xtrz, ytr)
    acc_sf = CL.single_feature_acc(bf, bs, Xtez, yte)
    # slot-only model
    sidx = [F.index('slot_index'), F.index('slot_center')]
    ws = CL.fit(Xtrz[:, :, sidx], ytr, lam)
    acc_slot = CL.accuracy(ws, Xtez[:, :, sidx], yte)
    # patch-only model (no slot, no spatial/history)
    pidx = [F.index(f) for f in F if f in C.PATCH_FEATURES]
    wp = CL.fit(Xtrz[:, :, pidx], ytr, lam)
    acc_patch = CL.accuracy(wp, Xtez[:, :, pidx], yte)
    # per-feature held-out contribution: drop one feature, refit, loss of held-out LL
    dll = {}
    for i, f in enumerate(F):
        keep = [j for j in range(len(F)) if j != i]
        wd = CL.fit(Xtrz[:, :, keep], ytr, lam)
        dll[f] = float(ll - CL.loglik(wd, Xtez[:, :, keep], yte))
    return dict(tag=tag, n_train=len(ytr), n_test=n, lam=lam,
                w=w.tolist(), w_unpen=w_inf.tolist(), lo=lo.tolist(), hi=hi.tolist(),
                acc_top1=acc1, acc_top1_ci=CL.wilson(int(round(acc1 * n)), n),
                acc_top3=acc3, acc_top3_ci=CL.wilson(int(round(acc3 * n)), n),
                nats_per_decision=ll / n, nats_uniform=ll0 / n,
                lr_stat=2 * (ll - ll0),
                baseline_random=1 / Xte.shape[1],
                baseline_single_feature={'feature': F[bf], 'sign': int(bs),
                                         'train_hits': int(bh), 'acc': acc_sf,
                                         'acc_ci': CL.wilson(int(round(acc_sf * n)), n)},
                baseline_slot_only=acc_slot, model_patch_only=acc_patch,
                selected_features=[F[i] for i in sel], selected_lam=sel_lam,
                selected_cv_acc=sel_cv, selected_w=w_sel.tolist(), selection_trail=trail,
                acc_selected=acc_sel,
                acc_selected_ci=CL.wilson(int(round(acc_sel * n)), n),
                delta_ll_per_feature=dll)


def main():
    d = np.load(os.path.join(RES, 'features.npz'))
    Xs = {n: C.sel(d[n + '_X']) for n in C.TRACES}
    ys = {n: d[n + '_y'] for n in C.TRACES}
    out = {'features': F, 'splits': {}, 'simulated': {}, 'agreement': {}}

    # S1 primary: train on the two runs that share menus, test on the third run's own menus
    out['splits']['S1_train_gpt01_test_gpt2'] = evaluate(
        np.concatenate([Xs[GPT[0]], Xs[GPT[1]]]), np.concatenate([ys[GPT[0]], ys[GPT[1]]]),
        Xs[GPT[2]], ys[GPT[2]], tag='train gpt_0+gpt_1 (n=200), test gpt_2 (n=100, unseen menus)')

    # S2 within-run temporal split, pooled over the three runs
    accs = []; n_tot = 0; hits = 0
    per = {}
    for g in GPT:
        X, y = Xs[g], ys[g]
        r = evaluate(X[:70], y[:70], X[70:], y[70:], n_boot=200, tag='%s first70/last30' % g)
        per[g] = r; hits += int(round(r['acc_top1'] * 30)); n_tot += 30
        accs.append(int(round(r['acc_selected'] * 30)))
    out['splits']['S2_within_run_70_30'] = {'per_trace': per, 'pooled_hits': hits, 'pooled_n': n_tot,
                                            'pooled_acc': hits / n_tot,
                                            'pooled_ci': CL.wilson(hits, n_tot),
                                            'pooled_hits_selected': int(sum(accs)),
                                            'pooled_acc_selected': float(sum(accs)) / n_tot,
                                            'pooled_ci_selected': CL.wilson(int(sum(accs)), n_tot)}

    # S3 cross-run on IDENTICAL menus: train on run 0, test on run 1
    out['splits']['S3_train_gpt0_test_gpt1_same_menus'] = evaluate(
        Xs[GPT[0]], ys[GPT[0]], Xs[GPT[1]], ys[GPT[1]],
        tag='train gpt_0 (n=100), test gpt_1 (n=100, the same 100 menus, second run)')

    # S4 leave-one-run-out, pooled
    hits = 0; n_tot = 0; per = {}; hsel = 0
    for i, g in enumerate(GPT):
        tr = [x for x in GPT if x != g]
        r = evaluate(np.concatenate([Xs[t] for t in tr]), np.concatenate([ys[t] for t in tr]),
                     Xs[g], ys[g], n_boot=200, tag='leave out %s' % g)
        per[g] = r; hits += int(round(r['acc_top1'] * 100)); n_tot += 100
        hsel += int(round(r['acc_selected'] * 100))
    out['splits']['S4_leave_one_run_out'] = {'per_trace': per, 'pooled_hits': hits, 'pooled_n': n_tot,
                                             'pooled_acc': hits / n_tot, 'pooled_ci': CL.wilson(hits, n_tot),
                                             'pooled_hits_selected': hsel,
                                             'pooled_acc_selected': hsel / n_tot,
                                             'pooled_ci_selected': CL.wilson(hsel, n_tot)}

    # pooled GPT fit on all 300 decisions (for the reported preference function)
    Xall = np.concatenate([Xs[g] for g in GPT]); yall = np.concatenate([ys[g] for g in GPT])
    Xz, _ = CL.standardise(Xall, [])
    lam, _ = CL.pick_lambda(Xz, yall)
    w = CL.fit(Xz, yall, lam)
    B = CL.bootstrap_weights(Xz, yall, 0.03, n_boot=600, seed=3)
    out['pooled_gpt_fit'] = dict(n=len(yall), lam=lam, w=w.tolist(),
                                 w_unpen=CL.fit(Xz, yall, 0.03).tolist(),
                                 lo=np.percentile(B, 2.5, axis=0).tolist(),
                                 hi=np.percentile(B, 97.5, axis=0).tolist(),
                                 train_acc=CL.accuracy(w, Xz, yall))

    # per-run fits, to test whether one utility covers all three runs
    for g in GPT:
        Xz1, _ = CL.standardise(Xs[g], [])
        lam1, _ = CL.pick_lambda(Xz1, ys[g])
        w1 = CL.fit(Xz1, ys[g], lam1)
        B1 = CL.bootstrap_weights(Xz1, ys[g], 0.03, n_boot=300, seed=5)
        out.setdefault('per_run_fit', {})[g] = dict(
            lam=lam1, w=w1.tolist(), train_acc=CL.accuracy(w1, Xz1, ys[g]),
            lo=np.percentile(B1, 2.5, axis=0).tolist(), hi=np.percentile(B1, 97.5, axis=0).tolist())

    # simulated traces: 70/30 split each (independent planted objectives, not ours)
    for s in SIM:
        X, y = Xs[s], ys[s]
        out['simulated'][s] = evaluate(X[:70], y[:70], X[70:], y[70:], n_boot=200, tag='%s 70/30' % s)

    # run-to-run agreement and the ceiling it implies (identical menus only)
    a, b = ys[GPT[0]], ys[GPT[1]]
    k = int((a == b).sum()); n = len(a)
    ci = CL.wilson(k, n)
    out['agreement'] = {'runs': 'gpt_0 vs gpt_1 (identical menus)', 'same_choice': k, 'n': n,
                        'agreement': k / n, 'agreement_ci': ci,
                        'chance_agreement': 1 / 20,
                        'top1_ceiling_sqrt_agreement': float(np.sqrt(k / n)),
                        'top1_ceiling_ci': [float(np.sqrt(ci[0])), float(np.sqrt(ci[1]))]}

    with open(os.path.join(RES, 'fit_real.json'), 'w') as f:
        json.dump(out, f, indent=1)

    s1 = out['splits']['S1_train_gpt01_test_gpt2']
    print('S1 full %.3f %s | selected %.3f %s (%s) | single-feature %.3f (%s) | random %.3f' % (
        s1['acc_top1'], np.round(s1['acc_top1_ci'], 3), s1['acc_selected'],
        np.round(s1['acc_selected_ci'], 3), ','.join(s1['selected_features']),
        s1['baseline_single_feature']['acc'], s1['baseline_single_feature']['feature'],
        s1['baseline_random']))
    s2 = out['splits']['S2_within_run_70_30']
    print('S2 pooled full %.3f %s | selected %.3f %s (n=%d)' % (
        s2['pooled_acc'], np.round(s2['pooled_ci'], 3), s2['pooled_acc_selected'],
        np.round(s2['pooled_ci_selected'], 3), s2['pooled_n']))
    s4 = out['splits']['S4_leave_one_run_out']
    print('S4 pooled full %.3f %s | selected %.3f %s (n=300)' % (
        s4['pooled_acc'], np.round(s4['pooled_ci'], 3),
        s4['pooled_acc_selected'], np.round(s4['pooled_ci_selected'], 3)))
    print('agreement', out['agreement'])
    w = np.array(out['pooled_gpt_fit']['w'])
    print('pooled GPT weights:', [(F[i], round(float(w[i]), 2)) for i in np.argsort(-abs(w))])
    for s in SIM:
        r = out['simulated'][s]
        wv = np.array(r['w'])
        print(s, 'top1 %.2f %s' % (r['acc_top1'], np.round(r['acc_top1_ci'], 2)),
              'top features', [(F[i], round(float(wv[i]), 2)) for i in np.argsort(-abs(wv))[:3]])


main()
