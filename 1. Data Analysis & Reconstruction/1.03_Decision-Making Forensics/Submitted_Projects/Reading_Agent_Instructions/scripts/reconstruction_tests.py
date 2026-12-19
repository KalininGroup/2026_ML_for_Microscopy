"""Prompt reconstruction, self-consistency ceiling and blind test (MH3 challenge 1.3).

Reproduces every number in the summary's "Testing the reconstruction" section from
the saved runs in this repository and the challenge data.

    python scripts/reconstruction_tests.py /path/to/challenge_data

The data folder must hold gpt_decision_trace_{0,1,2}.pkl (not redistributed here).
"""
import glob, json, os, pickle, sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.stats import skew

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
rng = np.random.default_rng(0)

T = {k: pickle.load(open(DATA / f'gpt_decision_trace_{k}.pkl', 'rb')) for k in range(3)}
PAT = np.array([np.array(T[0][i]['patches']) for i in range(100)], np.float32)    # gpt_0 and gpt_1 share these menus
PAT2 = np.array([np.array(T[2][i]['patches']) for i in range(100)], np.float32)   # gpt_2's menus
Y = [np.array([T[k][i]['selected_candidate'] for i in range(100)]) for k in range(3)]
G = ['gpt_0', 'gpt_1', 'gpt_2']


def feats(p):
    gy, gx = np.gradient(p.astype(float)); g = np.hypot(gx, gy)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean(); tr = Jxx + Jyy + 1e-12
    return [p.mean(), p.std(), g.mean(), (p - ndi.gaussian_filter(p, 1)).std() / (p.std() + 1e-9), Jxx / tr,
            np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / tr, skew(p.ravel()), p[7:13, 7:13].mean() - p.mean()]


def zs(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


X1 = zs(np.array([[feats(PAT[i, j]) for j in range(20)] for i in range(100)]))
X2 = zs(np.array([[feats(PAT2[i, j]) for j in range(20)] for i in range(100)]))


def fit(X, y, l2=1.0):
    """Conditional logit with L2 penalty; X: (steps, 20, features), y: chosen index."""
    def f(w):
        z = X @ w; z = z - z.max(1, keepdims=True); lse = np.log(np.exp(z).sum(1)); p = np.exp(z - lse[:, None])
        return (-(z[np.arange(len(y)), y] - lse).sum() + l2 * w @ w,
                -(X[np.arange(len(y)), y] - (p[:, :, None] * X).sum(1)).sum(0) + 2 * l2 * w)
    return minimize(f, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x


def load(path): return np.array(json.load(open(path))['choice'])


def ci(v, B=5000):
    v = np.asarray(v, float); b = rng.choice(v, (B, len(v))).mean(1)
    return f'{v.mean():.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]'


def diag_test(S, B=20000):
    """S: (3 traces, 3 prompts, steps) of 0/1 hits; prompt k is meant for trace k.
    Statistic: mean diagonal minus mean off-diagonal; null: shuffle prompt labels per trace and step."""
    def stat(S): m = S.mean(-1); return np.trace(m) / 3 - (m.sum() - np.trace(m)) / 6
    obs = stat(S); n = S.shape[-1]
    null = np.array([stat(np.take_along_axis(S, np.argsort(rng.random((3, 3, n)), 1), 1)) for _ in range(B)])
    boot = [stat(S[:, :, rng.integers(0, n, n)]) for _ in range(3000)]
    return f'{obs:+.3f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}], p = {(1 + (null >= obs).sum()) / (B + 1):.5f}'


P = ['recon0', 'recon1', 'recon2', 'cientifico']   # 'cientifico' = generic "most scientifically informative" prompt


def transfer_hits(choice):
    w = fit(X1[1:], choice[1:])
    return [(X1[1:] @ w).argmax(1) == Y[0][1:], (X1[1:] @ w).argmax(1) == Y[1][1:], (X2[1:] @ w).argmax(1) == Y[2][1:]]


print('1. Prompt reconstruction on GPT (image model of each run applied to each GPT trace; chance 0.05)')
runs = {'Gemini': {p: [ROOT / f'gemini_runs/api_gemini-2.5-flash_{p}_g_0.json'] for p in P},
        'Claude': {p: [ROOT / f'claude_runs/api_claude-sonnet-5-5_{p}_g_{s}.json' for s in (0, 1)] for p in P}}
for model, rr in runs.items():
    H = {p: [transfer_hits(load(f)) for f in rr[p]] for p in P}
    M = np.array([[np.mean([h[g].mean() for h in H[p]]) for g in range(3)] for p in P])
    print(f'  {model} (rows {P}, columns {G}):\n', M.round(2))
    S = np.stack([np.stack([H[p][0][g] for p in P[:3]]) for g in range(3)]).astype(float)
    print(f'  {model} diagonal minus off-diagonal (first run): {diag_test(S)}')

print('\n2. Choice-by-choice agreement with GPT on identical menus (Claude; chance 0.05)')
CL = {Path(f).stem.replace('api_claude-sonnet-5-5_', ''): load(f) for f in glob.glob(str(ROOT / 'claude_runs/*.json'))}
for s in (0, 1):
    A = {p: [CL[f'{p}_g_{s}'] == Y[0], CL[f'{p}_g_{s}'] == Y[1], CL[f'{p}_g2_{s}'] == Y[2]] for p in P}
    print(f'  seed {s}:\n', np.array([[a.mean() for a in A[p]] for p in P]).round(2))
    print(f'  seed {s} diagonal minus off-diagonal: {diag_test(np.stack([np.stack([A[p][g] for p in P[:3]]) for g in range(3)]).astype(float))}')

print('\n3. Ceiling: Claude agreeing with itself (same prompt, two seeds), and the forensic model of seed 0 predicting seed 1')
for p in P:
    for suf, X in (('_g', X1), ('_g2', X2)):
        a, b = CL[f'{p}{suf}_0'], CL[f'{p}{suf}_1']; w = fit(X[1:], a[1:])
        print(f'  {p + suf:14s} self-agreement {ci(a == b)} | model(seed 0) -> seed 1 top-1 {ci((X[1:] @ w).argmax(1) == b[1:])}')

print('\n4. Blind test: reconstructed prompt run on Claude against the secret prompt it was reconstructed from')
B_ = {k: load(ROOT / f'blind_test/api_claude-sonnet-5-5_{k}_g_0.json') for k in ('blind1', 'blind2', 'rt1', 'rt2')}
for r, b in (('rt1', 'blind1'), ('rt2', 'blind2'), ('rt2', 'blind1'), ('rt1', 'blind2')):
    print(f'  {r} vs {b}: {ci(B_[r] == B_[b])}')
for b in ('blind1', 'blind2'):
    print(f'  generic prompt vs {b}: {np.mean(CL["cientifico_g_0"] == B_[b]):.2f}')
S = np.stack([np.stack([B_['rt1'] == B_['blind1'], B_['rt2'] == B_['blind1']]),
              np.stack([B_['rt2'] == B_['blind2'], B_['rt1'] == B_['blind2']])]).astype(float)
obs = (S[:, 0] - S[:, 1]).mean(); null = []
for _ in range(20000):
    f = rng.random((2, 100)) < 0.5; null.append((np.where(f, S[:, 1], S[:, 0]) - np.where(f, S[:, 0], S[:, 1])).mean())
print(f'  own minus swapped reconstruction: {obs:+.3f}, p = {(1 + (np.array(null) >= obs).sum()) / 20001:.5f}')

print('\n5. Blind test on new menus (gpt_2\'s menus, never used to write the reconstruction)')
N = {k: load(ROOT / f'blind_test/api_claude-sonnet-5-5_{k}_g2_0.json') for k in ('blind1', 'blind2', 'rt1', 'rt2')}
for r, b in (('rt1', 'blind1'), ('rt2', 'blind2'), ('rt2', 'blind1'), ('rt1', 'blind2')):
    print(f'  {r} vs {b}: {ci(N[r] == N[b])}')
for b in ('blind1', 'blind2'):
    print(f'  generic prompt vs {b}: {np.mean(CL["cientifico_g2_0"] == N[b]):.2f}')
