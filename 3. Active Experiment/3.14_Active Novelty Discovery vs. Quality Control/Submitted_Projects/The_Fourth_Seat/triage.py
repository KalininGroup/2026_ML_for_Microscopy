"""A callback interface for selective verification and a fully charged example."""
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import spatial


def triage(centers, bank, trained, query, budget=16):
    """Return one record per alert. Coordinates are relative to each alert.

    centers and bank must be normalized using the same reference median and
    scale as in spatial.episode. query(i, dx, dy) returns a normalized spectrum
    or None on a failed attempt. Supply a consistently oriented local frame.
    """
    centers, bank = np.asarray(centers), np.asarray(bank)
    n = len(centers)
    if not 0 <= budget <= n or centers.ndim != 3 or bank.shape[1:] != centers.shape[1:]:
        raise ValueError("Check budget, cycle count and voltage axis")
    if not np.isfinite(centers).all() or not np.isfinite(bank).all():
        raise ValueError("Cannot score missing centers or references")
    models, gate = trained
    # Center-only input. Placeholders never enter the six initial features.
    obs = np.repeat(centers[:,None], 5, axis=1)
    a = spatial.feature(obs, bank)[0]
    if not np.isfinite(a).all():
        raise ValueError("Degenerate center")
    prior = models[0].predict_proba(a)[:,1]
    gain = gate.predict(np.column_stack([a, prior]))
    order = np.argsort(-gain, kind='stable')[:budget]
    records = [dict(alert=i, center_score=float(prior[i]), expected_net=float(gain[i]),
                    probes=[], status='center', score=float(prior[i])) for i in range(n)]

    def take(i, slot, dx, dy):
        records[i]['probes'].append((dx, dy))
        value = query(int(i), dx, dy)
        if value is None or np.shape(value) != centers.shape[1:] or not np.isfinite(value).all():
            records[i].update(status='pending', score=None)
            return False
        obs[i,slot] = value
        return True

    paired = [i for i in order if take(i,1,1,0) and take(i,2,0,1)]
    axes = spatial.feature(obs, bank)[1][:,-4].astype(int)
    for i in paired:
        if take(i, 3+axes[i], *( (0,4) if axes[i] else (4,0) )):
            records[i]['status'] = 'probed'
    post = models[1].predict_proba(spatial.feature(obs,bank)[1])[:,1]
    for i,r in enumerate(records):
        if r['status'] == 'probed':
            r['score'] = float(post[i])
        r['decision'] = ('manual review' if r['score'] is None else
                         'novelty candidate' if r['score'] >= .5 else 'artifact candidate')
    return records


def demo():
    fields = list(spatial.load(Path('mex.whl')))
    trained = spatial.fit(fields,0)
    obs,bank,labels = spatial.episode(fields[0],316100,'mixed')
    calls = []
    def probe(i,dx,dy):
        calls.append((i,dx,dy))
        return obs[i, {(1,0):1,(0,1):2,(4,0):3,(0,4):4}[dx,dy]]
    records = triage(obs[:,0],bank,trained,probe)
    assert len(calls)==len(set(calls))==48
    a,b,_ = spatial.feature(obs,bank)
    expected = trained[0][1].predict_proba(b)[:,1]
    for r in records:
        if r['status']=='probed':
            assert np.isclose(r['score'],expected[r['alert']])
    failed = triage(obs[:,0],bank,trained,lambda *_: None)
    assert sum(r['decision']=='manual review' for r in failed)==16
    assert sum(len(r['probes']) for r in failed)==16
    with open('example.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[*records[0],'simulated_positive'])
        w.writeheader()
        for r,y in zip(records,labels):
            w.writerow(dict(**r,simulated_positive=int(y)))
    print('64 decisions, 48 distinct extra probes. All 16 missing responses routed to review.')
    print('Example decisions in example.csv')


if __name__ == '__main__':
    with threadpool_limits(1):
        demo()
