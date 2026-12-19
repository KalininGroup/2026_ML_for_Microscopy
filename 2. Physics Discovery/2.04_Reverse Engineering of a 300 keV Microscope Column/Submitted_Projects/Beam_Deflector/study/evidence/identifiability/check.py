"""Verify class-count arithmetic from a released local summary folder only."""
import csv
from pathlib import Path

def rows(root,name):
    file=root/(name+'.csv')
    assert file.is_file() and not file.is_symlink()
    with file.open(newline='') as f:
        r=csv.DictReader(f)
        return [dict((k,v if k in ('method','reference','parameter','contrast') else int(v)) for k,v in t.items()) for t in r]

def main(root):
    cols=('well','coarse','not')
    types=('gun_deflector.z_mm','gun_deflector.gain_mT_per_unit','gun_deflector.rotation_deg')
    ref=dict(zip(types,('not','well','coarse')))
    S=rows(root,'summary')
    G=rows(root,'components')
    T=rows(root,'ref_matrix')
    D=rows(root,'delta')
    assert (len(S),len(G),len(T),len(D))==(8,24,24,21)
    assert len(set(x['method'] for x in S))==8
    by={}
    other=[]
    for s in S:
        k=s['method']
        target={r['reference']:r for r in T if r['method']==k}
        components={r['parameter']:r for r in G if r['method']==k}
        assert set(target)==set(cols) and set(components)==set(types)
        for g,t in ref.items():
            b=components[g]
            assert b['reference']==t and b['exact']==b[t] and sum(b[j] for j in cols)==63
            assert all(0<=b[j]<=63 for j in cols)
            assert all(b[j]<=target[t][j] for j in cols)
        assert [sum(target[c][j] for j in cols) for c in cols]==[2331,630,315]
        assert all(sum(target[c][j] for c in cols)==s['reported_'+j] for j in cols)
        conf=sum(target[c][c] for c in cols)
        assert conf==s['exact']==s['gun_exact']+s['other_exact']
        assert sum(v['exact'] for v in components.values())==s['gun_exact']
        assert target['coarse']['well']+target['not']['well']+target['not']['coarse']==s['reported_narrower_class']
        assert target['coarse']['not']+target['well']['not']+target['well']['coarse']==s['reported_wider_class']
        assert conf+s['reported_narrower_class']+s['reported_wider_class']==3276
        by[k]=components
        other.append(tuple(target[ref[g]][j]-components[g][j] for g in types for j in cols))
    assert len(set(other))==1 and sum(other[0])==3087
    for k in set(by)-{'full'}:
        delta={r['parameter']:r for r in D if r['contrast']=='full_minus_'+k}
        assert set(delta)==set(types)
        for key in types:
            d=delta[key]
            x=by['full'][key]['exact'];y=by[k][key]['exact']
            assert d['delta']==x-y
            shared=[i for i in range(64) if i<=min(x,y) and 63-x-y+i>=0]
            vals=[(x-i,y-i,63-x-y+2*i) for i in shared]
            for name,v in zip(('newly_match','lose_match','status_same'),zip(*vals)):
                assert (d[name+'_min'],d[name+'_max'])==(min(v),max(v))
            assert d['class_same_max']==63-sum(abs(by['full'][key][c]-by[k][key][c]) for c in cols)//2
            assert d['class_same_min']==sum(max(0,by['full'][key][c]+by[k][key][c]-63) for c in cols)
    print('PASS eight methods, 3,276 class entries per method, 3,087 invariant nongun margins, 21 component contrasts and transition bounds.')
def inspect(root):
    """Cross-check counts against each reported SD category and the public nominal ratio."""
    with (root/'margins.csv').open(newline='') as f:items=list(csv.DictReader(f))
    assert len(items)==416
    by={}
    cols=['well','coarse','not']
    refs={}
    for r in items:
        p=r['parameter'];h=float(r['nominal_sd_over_prior'])
        assert 0<h<=1 and r['reference']==('well' if h<.1 else 'coarse' if h<.5 else 'not')
        data=tuple(int(r['reported_'+k]) for k in cols)
        assert sum(data)==63 and min(data)>=0
        assert refs.setdefault(p,(h,r['reference']))==(h,r['reference'])
        arr=by.setdefault(r['method'],{})
        assert p not in arr
        arr[p]=data
    assert len(refs)==52 and [sum(x[1]==k for x in refs.values()) for k in cols]==[37,10,5]
    names={x['method'] for x in rows(root,'summary')}
    assert set(by)==names
    for x in rows(root,'ref_matrix'):
        d=by[x['method']]
        assert set(d)==set(refs)
        for j,col in enumerate(cols):
            assert x[col]==sum(v[j] for p,v in d.items() if refs[p][1]==x['reference'])
    for x in rows(root,'components'):
        assert by[x['method']][x['parameter']]==tuple(x[k] for k in cols)
    for name,d in by.items():
        assert all(v==by['full'][p] for p,v in d.items() if not p.startswith('gun_deflector.'))
        other=[v for p,v in d.items() if refs[p][1]=='not' and not p.startswith('gun_deflector.')]
        assert len(other)==4 and tuple(map(sum,zip(*other)))==(251,1,0)
    print('PASS 416 public class-frequency rows and all eight reference cross-tables. No raw cases were required.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O.')
    root=Path(__file__).resolve().parent/'released'
    main(root)
    inspect(root)
