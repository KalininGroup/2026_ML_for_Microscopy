"""Audit saved predictions, with no tracking or second fit."""
import csv,sys,json
from pathlib import Path
from collections import Counter

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def check(folder,source=None):
    data=rows(folder/'iv.csv')
    drift=rows(folder/'drift.csv')
    scans=[int(r['scan']) for r in drift]
    assert scans==sorted(set(scans)) and set(scans)<=set(range(24,106))
    assert all(s%2==0 and b==s+1 for s,b in zip(scans[::2],scans[1::2]))
    if source:
        import numpy as np
        import replay
        field=replay.load(source)
        with np.load(folder/'maps.npz',allow_pickle=False) as f:
            assert f['scans'].tolist()==scans
            aligned=f['aligned_nA']
            for i,r in enumerate(drift):
                if r['support']=='none':
                    assert np.isnan(aligned[i]).all()
                else:
                    y,x=128+float(r['dy']),128+float(r['dx'])
                    a,b=int(y),int(x)
                    ay,ax=y-a,x-b
                    chip=field[scans[i]-24,6:8,a:a+2,b:b+2].astype(float)
                    pixel=np.array([1-ay,ay])@chip@np.array([1-ax,ax])
                    assert np.allclose(aligned[i,:,128,128],pixel,atol=1e-6)
    count=Counter()
    pairs={}
    for r in data:
        s=int(r['first'])
        assert s in scans[::2] and float(r['V'])==round(2-0.1*((s-24)//2),1)
        key=(r['track'],s)
        assert r['direction'] in ('trace','retrace')
        assert r['direction'] not in pairs.setdefault(key,{})
        pairs[key][r['direction']]=r
        count[(r['direction'],r['flag'])]+=1
        if not int(r['usable']):
            assert not r.get('contrast_mean') and not r['segment'] and r['flag']=='abstain'
            continue
        assert int(r['localized']) and int(r['segment'])>=1
        for offset,repeat in enumerate('ab'):
            p=[float(r['ap_'+axis+'_'+repeat]) for axis in 'yx']
            a,b,c=[float(r[k+'_'+repeat]) for k in ('disk','background','contrast')]
            assert abs(a-b-c)<2e-6
            if source:
                y,x=map(int,p)
                image=field[s+offset-24,6+int(r['direction']=='retrace')]
                yy,xx=np.indices((41,41))-20
                d=yy**2+xx**2
                chip=np.zeros((41,41))
                fy,fx=p[0]-y,p[1]-x
                for iy,wy in enumerate([1-fy,fy]):
                    for ix,wx in enumerate([1-fx,fx]):
                        if wy*wx:
                            chip+=wy*wx*image[y+iy+yy,x+ix+xx].astype(float)
                assert abs(chip[d<=25].mean()-a)<3e-6
                assert abs(chip[(d>=144)&(d<=400)].mean()-b)<3e-6
        for k in ('disk','background','contrast'):
            a,b=[float(r[k+'_'+suffix]) for suffix in 'ab']
            assert (a+b)/2==float(r[k+'_mean']) and abs(a-b)/2==float(r[k+'_half_range'])
    for k,g in pairs.items():
        assert all(g['trace'][field]==g['retrace'][field] for field in ['usable','status','segment','V'])
    ranges=rows(folder/'ranges.csv')
    assert sum(int(r['pairs']) for r in ranges)==len(data)
    for r in ranges:
        assert round((float(r['from_V'])-float(r['to_V']))*10)+1==int(r['pairs'])
    assert len(pairs)==len({t for t,s in pairs})*len(scans)//2
    print(folder.name,len(data),dict(count))

if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
