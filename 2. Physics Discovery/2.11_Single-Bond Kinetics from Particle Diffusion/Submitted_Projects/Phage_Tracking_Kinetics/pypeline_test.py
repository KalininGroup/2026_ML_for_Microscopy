"""Test movies only. N is not given for them, so each movie is decoded with N = 6 and N = 18.
Run from the folder that holds conditions.csv. Writes submission/params_test.csv and submission/bonds/."""
import numpy as np
import pandas as pd
from pathlib import Path

A = 0.89      # D(k) = D_anchor / k**A
W = 5         # window (steps) for the local mean squared step
SIGMA = 1.0   # scatter of ln(rho_rel) around A*ln(k)
JUMP = 3      # largest change of k between two frames
COLS = ['kon', 'ktot', 'kdig', 'D_anchor']

cond = pd.read_csv('conditions.csv')
LPS = next(c for c in cond.columns if 'lps' in c.lower())   # relative LPS concentration column


# ---------- same as in v3.py ----------

def span(s):
    return s.max() - s.min()


def movies(folder):
    m = pd.read_csv(f'{folder}/movies.csv')
    if 'condition_id' in m:
        m = m.merge(cond, on='condition_id', suffixes=('', '_cond'))
    return m.set_index('movie_id')


def tracks(folder, movie_id):
    d = pd.read_parquet(f'{folder}/tracks/{movie_id}.parquet')
    return d.sort_values(['track_id', 'frame']).reset_index(drop=True)


def transition_costs(n=18):
    """V(dk) = -ln P(dk), P from the labelled examples."""
    dk = pd.concat(tracks('examples_bonds', f.stem).groupby('track_id').bonds.diff()
                   for f in Path('examples_bonds/tracks').glob('*.parquet')).dropna().astype(int)
    p = dk.value_counts(normalize=True)
    pj = np.array([p.get(j, 1e-9) for j in range(-JUMP, JUMP + 1)])
    d = np.arange(n)[None, :] - np.arange(n)[:, None]                    # to - from
    return np.where(abs(d) <= JUMP, -np.log(pj[np.clip(d, -JUMP, JUMP) + JUMP]), np.inf)


def viterbi(E, V):
    """E[i, k]: cost of k+1 bonds at position i. V[j, k]: cost of going from j+1 to k+1 bonds."""
    back = np.zeros(E.shape, int)
    cost = E[0]
    for i in range(1, len(E)):
        step = cost[:, None] + V
        back[i] = step.argmin(0)
        cost = step.min(0) + E[i]
    k = [cost.argmin()]
    for i in range(len(E) - 1, 0, -1):
        k.append(back[i, k[-1]])
    return np.array(k[::-1]) + 1


def decode(df, N):
    """Adds the column 'bonds'. Returns df, frame time, D_anchor."""
    dt = span(df.t_s) / span(df.frame)
    g = df.groupby('track_id')
    dx, dy = g.x_um.diff(), g.y_um.diff()
    d2 = dx**2 + dy**2                                                   # squared step into each position
    noise = max(0, -2 * (dx * dx.shift(-1) + dy * dy.shift(-1)).mean())  # F_noise = 4 sigma_loc^2
    last = g.frame.transform('max')
    leaving = (df.frame == last) & (last < df.frame.max())               # last position before k = 0: one bond
    ref = d2[leaving].mean() - noise                                     # 4 D_anchor dt
    msd = d2.groupby(df.track_id).rolling(W, center=True, min_periods=1).mean().droplevel(0).sort_index()
    rho = ref / (msd.fillna(ref + noise) - noise).clip(lower=ref / N**A)  # rho / rho_1, at most N**A
    E = (np.log(rho.values)[:, None] - A * np.log(np.arange(1, N + 1)))**2 / (2 * SIGMA**2)
    bonds = np.ones(len(df), int)
    for i in g.indices.values():                                         # rows of one track
        bonds[i] = viterbi(E[i], V[:N, :N])
    return df.assign(bonds=bonds), dt, ref / (4 * dt)


def kinetics(df, N, dt, lps, label):
    g = df.groupby('track_id')
    dk = g.bonds.diff().fillna(0)
    f0, f1 = df.frame.min(), df.frame.max()
    first, last = g.frame.transform('min'), g.frame.transform('max')
    exits = ((df.frame == last) & (last < f1)).sum()                     # track ended: last bond lost
    land = df.frame[(df.frame == first) & (first > f0)]                  # landings during the movie
    early = (land <= (f0 + f1) / 2).sum()
    late = len(land) - early
    decay = max(0, 2 * np.log((early + 1) / (late + 1)) / ((f1 - f0) * dt))  # landing rate ~ c(t) = exp(-decay t)
    c = np.exp(-decay * (df.frame - f0) * dt)
    kon = dk.clip(lower=0).sum() / ((N - df.bonds) * c).sum() / dt       # gains / sum of (N-k) c dt
    ktot = (exits - dk.clip(upper=0).sum()) / df.bonds.sum() / dt        # losses / sum of k dt  (koff + kdig)
    on_surface = df.bonds.sum() / (f1 - f0 + 1) / label                  # bonds of all particles, mean per frame
    kdig = decay * lps * span(df.x_um) * span(df.y_um) / on_surface      # up to the unknown LPS density
    return kon, ktot, kdig


# ---------- new for the test movies ----------

def estimate(df, N, m):
    """Bonds, and (kon, ktot, kdig, D_anchor) before scaling."""
    df, dt, D = decode(df, N)
    return df, (*kinetics(df, N, dt, m[LPS], m.label_fraction), D)


V = transition_costs()
Path('submission/bonds').mkdir(parents=True, exist_ok=True)

# one scale per parameter from the kinetics examples (true / estimated), as in v3.py
true = pd.read_csv('examples_kinetics/kinetics.csv').set_index('movie_id')
true['ktot'] = true.koff + true.kdig
est = pd.DataFrame({mid: estimate(tracks('examples_kinetics', mid), int(m.max_multivalency), m)[1]
                    for mid, m in movies('examples_kinetics').iterrows()}, index=COLS).T
scale = (true[COLS] / est).replace([0, np.inf], np.nan).median().fillna(0)

# rule for N, set on the data movies (N known):
# decode with N = 18 and look at the share of positions with more than 6 bonds
data = movies('data')
share = pd.Series({mid: (decode(tracks('data', mid), 18)[0].bonds > 6).mean() for mid in data.index})
med = share.groupby(data.max_multivalency).median()
cut = med.mean()                                                         # halfway between N = 6 and N = 18 movies
right = ((share > cut) == (data.max_multivalency == 18)).mean()
print('median share of positions with > 6 bonds, by true N:', med.round(3).to_dict())
print(f'rule: N = 18 if share > {cut:.3f}; right for {right:.0%} of data movies')

test = pd.read_csv('test/movies.csv').set_index('movie_id')
for col in (LPS, 'label_fraction'):
    if col not in test:
        print(f'test/movies.csv has no {col}: using 1')
        test[col] = 1.0

out = {}
for mid, m in test.iterrows():
    t = tracks('test', mid)
    both = {N: estimate(t, N, m) for N in (6, 18)}                       # try both
    N = 18 if (both[18][0].bonds > 6).mean() > cut else 6
    df, est = both[N]
    df[['track_id', 'frame', 'bonds']].to_csv(f'submission/bonds/{mid}.csv', index=False)
    out[mid] = (*est, N)

r = pd.DataFrame.from_dict(out, orient='index', columns=COLS + ['N'])
print('chosen N:', r.N.value_counts().to_dict())
r[COLS] = r[COLS] * scale
r['kdig'] = np.minimum(r.kdig, r.ktot)
r['koff'] = r.ktot - r.kdig
ids = pd.read_csv('submission_template_test.csv').movie_id
r.loc[ids, ['kon', 'koff', 'kdig', 'D_anchor']].to_csv('submission/params_test.csv', index_label='movie_id')