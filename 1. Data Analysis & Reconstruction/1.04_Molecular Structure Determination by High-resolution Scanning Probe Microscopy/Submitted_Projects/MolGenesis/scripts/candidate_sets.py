"""Turn the question around: not "which molecule is it" but "which candidates can we NOT exclude".

    python scripts/candidate_sets.py <path to ResolveFusion> <out dir>

Three analyses on the ResolveFusion cached scores (selected stage: Independent). Nothing is re-simulated.

1. CANDIDATE SETS WITH COVERAGE (split conformal prediction). For a stack, keep every candidate whose score is
   within q of the top score. q is chosen on calibration molecules as the smallest gap that would have kept
   the true molecule in 90 % of them (with the usual finite-sample correction), then applied to molecules from
   held-out core families. If calibration and test are alike, the set contains the truth at least 90 % of the
   time, whatever the score distribution. The SIZE of the set is the honest confidence: 1 = identified,
   40 = "one of these forty". Reported: coverage, set size, how many core families and side groups the set
   spans, coverage per difficulty band, and what happens when the truth is removed from the library.

2. ARE THE MEASURED FIELDS LIKE THE SIMULATED ONES? Top score and lead of each measured field are placed in the
   distribution of the same quantities over simulated stacks (truth present / truth removed / family removed).
   If measured scores sit outside everything simulated, no simulation-calibrated statement transfers.

3. THE SETS FOR THE MEASURED FIELDS: for each of the 13 unknown fields and the 3 control sets, the candidate set
   at the simulation-calibrated q, and whether the known control molecule is inside it.

4. WHICH SIDE GROUPS GET CONFUSED. From the simulated stacks: for molecule i and every same-core sibling j, the
   gap score(i) - score(j). Averaged by (true group, rival group) this is a confusability table. Checked
   against itself: the rival nearest on the mild-noise stack should be the wrong pick on the strong-noise stack.

Intervals: 95 %, 2000 resamples of molecules.
"""
import json, os, sys
from pathlib import Path
import numpy as np

rf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import CAT, FAM, IDS, N            # noqa: E402
from fusion_model import read_cases                 # noqa: E402
import pandas as pd                                 # noqa: E402

ALPHA, K, NBOOT = 0.10, 4, 2000
rng = np.random.default_rng(7)
cases = [(j, rep, X[:, 7]) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); REP = np.array([c[1] for c in cases]) % 2; S = np.stack([c[2] for c in cases]); M = len(cases)
GROUP = np.array([g["group"].split("_")[0] for g in CAT]); IDX = {k: i for i, k in enumerate(IDS)}
top = S.max(1); gap_true = top - S[np.arange(M), G]; right = S.argmax(1) == G
srt = np.sort(S, 1); lead = srt[:, -1] - srt[:, -2]

def fam_folds(seed):
    fams = np.random.default_rng(seed).permutation(np.unique(FAM)); size = np.array([(FAM[G] == f).sum() for f in fams]); load = np.zeros(K); of = {}
    for q in np.argsort(-size):
        f = int(load.argmin()); of[fams[q]] = f; load[f] += size[q]
    return np.array([of[f] for f in FAM[G]])
def qhat(g, alpha=ALPHA):                                                      # conformal quantile with finite-sample correction
    n = len(g); return float(np.sort(g)[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)])
def boot(fn):
    by = [np.flatnonzero(G == j) for j in range(N)]; v = [fn(np.concatenate([by[j] for j in rng.integers(0, N, N)])) for _ in range(NBOOT)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

# ---- 1. sets, cross-fitted over core families (5 repeats of a 4-fold rotation; calibration = one other fold)
SEEDS = 5; Q = np.zeros((SEEDS, M))
for s in range(SEEDS):
    fold = fam_folds(s)
    for f in range(K): Q[s, fold == f] = qhat(gap_true[fold == (f + 1) % K])
q_case = Q.mean(0); q_all = qhat(gap_true)
inset = (top[:, None] - S) <= q_case[:, None]                                  # M x N
size = inset.sum(1); covered = inset[np.arange(M), G]
n_fam = np.array([len(set(FAM[r])) for r in inset]); n_grp = np.array([len(set(GROUP[r])) for r in inset])
fam_ok = np.array([len(set(FAM[r])) == 1 and FAM[r][0] == FAM[G[i]] for i, r in enumerate(inset)])
# truth removed: same rule on the library without the true molecule
S_rm = S.copy(); S_rm[np.arange(M), G] = -np.inf; top_rm = S_rm.max(1); size_rm = ((top_rm[:, None] - S_rm) <= q_case[:, None]).sum(1)
def summ(mask, name):
    f = lambda idx: covered[idx][mask[idx]].mean() if mask[idx].any() else np.nan
    return dict(group=name, n=int(mask.sum()), coverage=float(covered[mask].mean()), coverage_ci95=boot(f), median_size=float(np.median(size[mask])),
                mean_size=float(size[mask].mean()), singletons=float((size[mask] == 1).mean()), singleton_right=float(right[mask & (size == 1)].mean()) if (mask & (size == 1)).any() else None)
allm = np.ones(M, bool); el = np.array([("N" in g["elements"]) for g in CAT])[G]
sets = [summ(allm, "all stacks"), summ(REP == 0, "mild noise"), summ(REP == 1, "strong noise"), summ(el, "contains nitrogen"), summ(~el, "no nitrogen"),
        summ(GROUP[G] == "NH2", "side group NH2"), summ(GROUP[G] == "Me", "side group Me"), summ(GROUP[G] == "OH", "side group OH"), summ(GROUP[G] == "H", "no side group (H)")]
size_hist = {str(k): int(((size >= lo) & (size <= hi)).sum()) for k, (lo, hi) in {"1": (1, 1), "2-3": (2, 3), "4-10": (4, 10), "11-30": (11, 30), "31+": (31, N)}.items()}

# the same at stricter targets: what does 95 % or 99 % coverage cost in set size?
levels = []
for alpha in (0.10, 0.05, 0.02, 0.01):
    Qa = np.zeros((SEEDS, M))
    for s in range(SEEDS):
        fold = fam_folds(s)
        for f in range(K): Qa[s, fold == f] = qhat(gap_true[fold == (f + 1) % K], alpha)
    qa = Qa.mean(0); ins = (top[:, None] - S) <= qa[:, None]; sz = ins.sum(1); cov = ins[np.arange(M), G]
    levels.append(dict(target=1 - alpha, q=float(qhat(gap_true, alpha)), coverage=float(cov.mean()), coverage_ci95=boot(lambda idx: cov[idx].mean()), mean_size=float(sz.mean()), median_size=float(np.median(sz)),
                       p90_size=float(np.percentile(sz, 90)), singletons=float((sz == 1).mean()), mean_families=float(np.mean([len(set(FAM[r])) for r in ins]))))

# ---- 2 and 3. measured fields
ranks = pd.read_csv("fusion_results/ranks.csv", dtype={"field": str}); KNOWN = {"H2Pc": "H2Pc_ref", "PTCDA": "PTCDA_ref", "repeat": "H2Pc_ref"}
sf = np.where(FAM[None, :] == FAM[G][:, None], -np.inf, S); top_f = sf.max(1)
pct = lambda v, ref: float((ref < v).mean())
fields = []
for name, g in ranks.groupby("field", sort=False):
    s = np.full(N, -np.inf)
    for cand, val in zip(g.candidate, g.Independent): s[IDX[cand]] = val
    o = np.argsort(-s); t = float(s[o[0]]); l = float(s[o[0]] - s[o[1]]); keep = (t - s) <= q_all; keep99 = (t - s) <= levels[-1]['q']
    r = dict(field=name, top_candidate=IDS[o[0]], top_score=t, lead=l, top_score_percentile_among_simulated_present=pct(t, top),
             top_score_percentile_among_simulated_family_removed=pct(t, top_f), lead_percentile_among_simulated_present=pct(l, lead),
             set_size=int(keep.sum()), set_families=sorted(set(FAM[keep]))[:25], n_set_families=len(set(FAM[keep])), n_set_groups=len(set(GROUP[keep])),
             set_top5=[IDS[i] for i in o[:5]], set_size_99=int(keep99.sum()), n_set_families_99=len(set(FAM[keep99])), set_families_99=sorted(set(FAM[keep99])))
    if name in KNOWN:
        k = IDX[KNOWN[name]]; r.update(known=KNOWN[name], known_rank=int(np.flatnonzero(o == k)[0]) + 1, known_in_set=bool(keep[k]), known_in_set_99=bool(keep99[k]), known_gap=float(t - s[k]))
    fields.append(r)
F = pd.DataFrame(fields); unk = F[F.get("known").isna()] if "known" in F else F

# ---- 4. confusability of side groups within a core
rows = []
for i in range(M):
    j = G[i]; sib = np.flatnonzero((FAM == FAM[j]) & (np.arange(N) != j))
    for k in sib: rows.append((GROUP[j], GROUP[k], S[i, j] - S[i, k], REP[i], j, k))
C = pd.DataFrame(rows, columns=["true", "rival", "gap", "rep", "j", "k"])
tab = C.groupby(["true", "rival"]).gap.agg(["mean", "count", lambda v: float((v <= 0).mean())]).reset_index(); tab.columns = ["true", "rival", "mean_gap", "n", "rival_wins"]
pairs = tab[tab.n >= 20].copy(); pairs["pair"] = pairs.apply(lambda r: " / ".join(sorted([r.true, r.rival])), axis=1)
sym = pairs.groupby("pair").apply(lambda d: pd.Series(dict(mean_gap=float(np.average(d.mean_gap, weights=d.n)), rival_wins=float(np.average(d.rival_wins, weights=d.n)), n=int(d.n.sum())))).reset_index().sort_values("mean_gap")
# self-check: nearest sibling on the mild stack predicts the wrong pick on the strong stack
hit = tot = 0; chance = []
for j in range(N):
    a = np.flatnonzero((G == j) & (REP == 0)); b = np.flatnonzero((G == j) & (REP == 1))
    if not len(a) or not len(b) or right[b[0]]: continue
    s0 = S[a[0]].copy(); s0[j] = -np.inf; pred5 = set(np.argsort(-s0)[:5]); tot += 1; hit += int(S[b[0]].argmax() in pred5); chance.append(5 / (N - 1))
wrong_same_core = float(np.mean(FAM[S.argmax(1)[~right]] == FAM[G[~right]]))

res = dict(target_coverage=1 - ALPHA, q_gap=q_all, coverage_levels=levels, n_stacks=M, n_molecules=N, sets=sets, set_size_histogram=size_hist,
           singleton_share=float((size == 1).mean()), singleton_right=float(right[size == 1].mean()),
           mean_families_in_set=float(n_fam.mean()), share_sets_single_family=float((n_fam == 1).mean()), share_sets_single_family_and_right=float(fam_ok.mean()),
           mean_groups_in_set=float(n_grp.mean()),
           truth_removed=dict(median_size=float(np.median(size_rm)), mean_size=float(size_rm.mean()), singletons=float((size_rm == 1).mean()),
                              note="with the truth removed every set is wrong by construction; a singleton here is a confident false identification"),
           measured_fields=fields,
           measured_summary=dict(n_unknown=int(len(unk)), median_set_size_unknown=float(unk.set_size.median()), min_set_size_unknown=int(unk.set_size.min()), max_set_size_unknown=int(unk.set_size.max()),
                                 median_top_score_unknown=float(unk.top_score.median()), median_top_score_simulated_present=float(np.median(top)), median_top_score_simulated_family_removed=float(np.median(top_f)),
                                 unknown_fields_below_all_simulated_present=int((unk.top_score < top.min()).sum()), unknown_fields_below_all_simulated_family_removed=int((unk.top_score < top_f.min()).sum()),
                                 simulated_present_min=float(top.min()), simulated_family_removed_min=float(top_f.min())),
           confusable_group_pairs=sym.to_dict("records"), wrong_pick_same_core=wrong_same_core,
           mild_predicts_strong=dict(errors_on_strong=tot, wrong_pick_was_in_mild_top5_rivals=hit, chance=float(np.mean(chance)) if chance else None))
(out / "candidate_sets.json").write_text(json.dumps(res, indent=1)); F.to_csv(out / "candidate_sets_fields.csv", index=False)
np.savez_compressed(out / "candidate_sets_arrays.npz", size=size, size_rm=size_rm, top=top, top_f=top_f, lead=lead, real_top=F.top_score.values, real_lead=F.lead.values, real_names=F.field.values.astype(str))
p = lambda x: f"{100*x:.0f} %"
print(f"q = {q_all:.4f}; target coverage {p(1-ALPHA)}")
for s_ in sets: print(f"  {s_['group']:20s} n={s_['n']:3d} coverage {p(s_['coverage'])} ({p(s_['coverage_ci95'][0])}-{p(s_['coverage_ci95'][1])}) median size {s_['median_size']:.0f} mean {s_['mean_size']:.1f} singletons {p(s_['singletons'])}")
for L in levels: print(f"  target {p(L['target'])}: q {L['q']:.4f} coverage {100*L['coverage']:.1f} % mean size {L['mean_size']:.1f} p90 size {L['p90_size']:.0f} singletons {p(L['singletons'])} families {L['mean_families']:.2f}")
print("size histogram", size_hist, "| singleton right", p(res["singleton_right"]), "| sets within one family", p(res["share_sets_single_family"]), "| mean families", round(res["mean_families_in_set"], 2))
print("truth removed: median size", res["truth_removed"]["median_size"], "singletons", p(res["truth_removed"]["singletons"]))
print(json.dumps(res["measured_summary"], indent=0))
print(F[["field", "top_candidate", "top_score", "top_score_percentile_among_simulated_present", "top_score_percentile_among_simulated_family_removed", "lead_percentile_among_simulated_present", "set_size", "set_size_99", "n_set_families_99"] + (["known_rank", "known_in_set", "known_in_set_99"] if "known" in F else [])].round(3).to_string(index=False))
print(sym.round(4).head(12).to_string(index=False)); print("wrong pick has the same core:", p(wrong_same_core), "| mild-predicts-strong:", hit, "of", tot, "chance", res["mild_predicts_strong"]["chance"])
