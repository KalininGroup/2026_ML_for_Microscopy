"""Offline audit of the submitted tables and causal input contract. No downloads."""
import csv
import json
from pathlib import Path
import numpy as np
from temporal import choose

ROOT = Path(__file__).resolve().parent


def rows(file):
    with (ROOT/'results'/file).open(newline='') as f:
        return list(csv.DictReader(f))


def spatial():
    s = rows('spatial.csv')
    assert len(s) == 450
    assert len({(r['field_idx'],r['mode'],r['policy'],r['k']) for r in s}) == 450
    for r in s:
        taken = float(r['selected'])
        assert (taken==int(r['k']) or r['policy']=='positive' and taken<=int(r['k']))
        assert float(r['cost']) == 192+3*taken
        assert np.isclose(float(r['accuracy']), (1+float(r['recall'])-float(r['fpr']))/2)
        if r['mode']=='alias':
            assert float(r['accuracy']) == .5
    for scenario in ['mixed','held','tilt','brief','alias']:
        for policy in ['uncertainty','gain']:
            data = [r for r in s if (r['mode'],r['policy'],r['k'])==(scenario,policy,'16')]
            assert len(data)==3
            acc = np.mean([float(r['accuracy']) for r in data])
            print(scenario,policy,f'{100*acc:.2f}%')
    ex = rows('example.csv')
    assert len(ex)==64 and sum(r['status']=='probed' for r in ex)==16
    assert {int(r['alert']) for r in ex if r['status']=='probed'} == set(
        np.argsort([-float(r['expected_net']) for r in ex],kind='stable')[:16])


def temporal():
    groups = json.loads((ROOT/'cohorts.json').read_text())
    flat = {k:sum(v,[]) for k,v in groups.items()}
    assert all(len(v)==len(set(v)) for v in flat.values())
    assert set(flat['boars_batch']).isdisjoint(flat['boars_forward'])
    table = rows('temporal.csv')
    index = {(r['cohort'],int(r['tile']),r['policy']):r for r in table}
    assert len(index)==len(table)==382
    for (name,tile,policy),r in index.items():
        group = set(groups[name][tile])
        shortlist = list(map(int,r['shortlist'].split()))
        paid = set(map(int,r['paid'].split()))
        assert len(shortlist)==len(set(shortlist))==4 and set(shortlist)<=group
        assert len(paid)==int(r['extra'])==(0 if policy=='early' else 24)
        assert paid<=group and (not paid or set(shortlist)<=paid)
        if policy.endswith('_guarded'):
            base = index[name,tile,policy.replace('_guarded','_ordinary')]
            assert r['paid']==base['paid']
            assert r['shortlist'].split()[:3]==base['shortlist'].split()[:3]
            if name=='boars_batch':
                assert int(r['persistent'])>=int(base['persistent'])
    for name,policy,expected in [
            ('boars_batch','batch_ordinary',(79,3)),('boars_batch','batch_guarded',(79,13)),
            ('boars_batch','batch_unguarded',(76,18)),('boars_forward','causal_ordinary',(25,0)),
            ('boars_forward','causal_guarded',(25,1)),('pmn_forward','early',(0,98)),
            ('pmn_forward','causal_ordinary',(0,11)),('pmn_forward','causal_guarded',(0,31))]:
        group = [index[name,i,policy] for i in range(len(groups[name]))]
        assert tuple(sum(int(r[k]) for r in group) for k in ['persistent','brief'])==expected
        print(name,policy,*expected)


def contract():
    rng = np.random.default_rng(314)
    for mode in ['causal','fixed']:
        for seed in range(12):
            data = rng.normal(size=(32,2,64))
            events = []
            def read(i,cycle):
                assert cycle in (1,2)
                if cycle==2:
                    assert events[-1]==(i,1)
                events.append((i,cycle))
                return data[i,cycle-1].copy()
            arms,paid = choose(range(32),read,mode,(seed,))
            assert [i for i,c in events if c==1]==list(range(32))
            assert [i for i,c in events if c==2]==paid and len(paid)==24
            data[list(set(range(32))-set(paid)),1] = np.nan
            events.clear()
            assert choose(range(32),read,mode,(seed,))==(arms,paid)


if __name__ == '__main__':
    spatial()
    temporal()
    contract()
    print('All checks passed.')
