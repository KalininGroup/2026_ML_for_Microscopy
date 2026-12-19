"""MicHack3 3.14. Four review slots, with a guarded alternative for slot four."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
HASHES = {
    'loop_mat.npy': '4bba369f08b818d4c67ba7ed6f080e57b02e8836e8d7985dfd0f004cdba1f132',
    'SSRPFM_Off_Field.h5': 'b402fa24341411473f7207f4bfa545e444b827ca4987d318ae4b1192a53b1a95',
}
BUDGET = 24


def load(folder, pmn):
    name = list(HASHES)[int(pmn)]
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError('Wrong file version for ' + name)
    if not pmn:
        return np.load(path, allow_pickle=False).transpose(0, 2, 1).astype(float)
    import h5py
    with h5py.File(path, 'r') as f:
        # Fitted PR, 3 aligned cycles. Drop the extra tail chirp 1051.
        pr = f['df/block0_values'][:, 902:1352]
    grid = np.arange(2500).reshape(50, 50)
    grid[1::2] = grid[1::2, ::-1].copy()
    return pr[grid.ravel()].reshape(2500, 3, 150)


def centered(x):
    return x - x.mean(axis=-1, keepdims=True)


def rms(x):
    return np.sqrt(np.mean(x*x, axis=-1))


def cosine(x, y):
    den = np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1)
    return np.clip(np.divide((x*y).sum(-1), den, out=np.full_like(den, np.nan),
                             where=den > 1e-14), -1, 1)


def extend(past, now, left, remaining):
    """Decide at the current coordinate with no access to future readings."""
    if not left:
        return False
    if left == remaining or len(past) == 0:
        return True
    ref = np.median(past, axis=0)
    return rms(now-ref) > np.quantile(rms(np.asarray(past)-ref), 1-left/remaining)


def choose(ids, read, mode='causal', seed=(314,)):
    """read(grid_id, cycle_number) returns one 1-D waveform. Cycles start at 1."""
    ids = np.asarray(ids)
    if len(ids) != 32 or len(set(ids)) != 32 or mode not in ('batch','fixed','causal'):
        raise ValueError('Use 32 unique sites and a supported mode')
    def waveform(site, cycle):
        x = np.asarray(read(int(site),cycle),dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all() or not x.size:
            raise ValueError('Invalid or missing waveform. Hold this block for review.')
        return x

    fixed = set(np.random.default_rng(seed).choice(32, BUDGET, replace=False))
    first, paid, second = [], [], []
    for i, site in enumerate(ids):
        now = centered(waveform(site, 1))
        take = (mode == 'fixed' and i in fixed) or (
            mode == 'causal' and extend(first, now, BUDGET-len(paid), 32-i))
        first.append(now)
        if take:
            paid.append(i)
            second.append(waveform(site, 2))
    ref = np.median(first, axis=0)
    x = np.asarray(first)-ref
    a = rms(x)
    order = np.lexsort((ids, -a))
    if mode == 'batch':  # Retrospective only. Requires access to past sites.
        paid = order[:BUDGET]
        second = [waveform(ids[i], 2) for i in paid]
    assert len(set(paid)) == len(second) == BUDGET
    ix = np.asarray(paid)
    y = centered(np.asarray(second, dtype=float))-ref
    b, c = rms(y), cosine(x[ix], y)
    ratio = np.divide(b, a[ix], out=np.full_like(b, np.nan), where=a[ix] > 1e-14)
    valid = np.isfinite(ratio) & np.isfinite(c) & np.isfinite(b)
    score = np.minimum(a[ix], b) * np.maximum(0, np.nan_to_num(c))
    top = np.lexsort((ids[ix], -score))[:4]
    high = a[ix] > np.quantile(a, .75)
    j = top[-1]
    stable = valid[j] and high[j] and ratio[j] >= .75 and c[j] >= .70
    eligible = valid & high & ((ratio <= .65) | (c <= .25))
    eligible[top] = False
    gain = a[ix]*np.maximum(1-np.minimum(1, ratio), 1-np.maximum(0, c))
    alt = top.copy()
    if eligible.any():
        alt[-1] = np.lexsort((ids[ix], -np.where(eligible, gain, -np.inf)))[0]
    arms = dict(early=order[:4], ordinary=ix[top], guarded=ix[top if stable else alt],
                unguarded=ix[alt])
    return {k:ids[v].tolist() for k,v in arms.items()}, ids[ix].tolist()


def evaluate(ids, first, last):
    """Late-cycle proxies. These are unavailable to choose()."""
    x = centered(first)
    ref = np.median(x, axis=0)
    a, b = rms(x-ref), rms(centered(last)-ref)
    c = cosine(x-ref, centered(last)-ref)
    strong = (a > np.quantile(a,.75)) & np.isfinite(c) & np.isfinite(b)
    persistent = strong & (b > np.quantile(b,.75)) & (c >= .70)
    brief = strong & ((b <= np.median(b)) | (c <= .25))
    return set(ids[persistent]), set(ids[brief])


def replay(name, groups, data):
    plans = []
    modes = ['batch'] if name.endswith('batch') else ['fixed','causal']
    def read(site, cycle):
        if cycle not in (1,2):
            raise ValueError('scoring data are sealed')
        return data[site,cycle-1].copy()
    for tile, group in enumerate(groups):
        for mode in modes:
            seed = (314,20261218,7468009 if name.startswith('pmn') else 9028,tile,33251)
            arms, paid = choose(group, read, mode, seed)
            for arm, selection in arms.items():
                if arm == 'early' and mode != modes[0]:
                    continue
                policy = 'early' if arm == 'early' else mode+'_'+arm
                plans.append((tile, policy, selection, [] if arm == 'early' else paid))
    # All choices for this cohort are frozen before scoring any block.
    for tile, policy, selection, paid in plans:
        ids = np.asarray(groups[tile])
        p, t = evaluate(ids, data[ids,0], data[ids,2])
        yield [name,tile,policy,len(paid),len(p.intersection(selection)),
               len(t.intersection(selection)),len(p),len(t),
               ' '.join(map(str,selection)), ' '.join(map(str,paid))]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=Path('.'))
    cli.add_argument('--boars-only',action='store_true')
    cli.add_argument('--out',type=Path,default=Path('temporal.csv'))
    args = cli.parse_args()
    cohorts = json.loads((ROOT/'cohorts.json').read_text())
    boars = load(args.data,False)
    with args.out.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow('cohort tile policy extra persistent brief available_p available_b shortlist paid'.split())
        for name, groups in cohorts.items():
            pmn = name.startswith('pmn')
            if pmn and args.boars_only:
                continue
            rows = list(replay(name, groups, load(args.data,True) if pmn else boars))
            w.writerows(rows)
            print(name,'/ persistent, brief, empty persistent blocks')
            for policy in dict.fromkeys(r[2] for r in rows):
                pairs = np.array([r[4:6] for r in rows if r[2] == policy])
                print(policy,*pairs.sum(0),sum(pairs[:,0]==0))


if __name__ == '__main__':
    main()
