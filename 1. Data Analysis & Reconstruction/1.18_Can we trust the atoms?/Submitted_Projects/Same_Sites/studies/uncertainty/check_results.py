"""Recalculate the numerical claims from saved rows without training code or a GPU."""
from pathlib import Path
import math,sys,statistics
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from archive import unpack,digest,here,cells,get
from verify import check
import numpy as np,csv

def rows(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    if not math.isclose(a,b,abs_tol=1e-8,rel_tol=0.):raise AssertionError((a,b))
def calc(rs,err='error',prefix=''):
    y=np.array([float(i[err])for i in rs])
    m=np.array([float(i[prefix+'pm'] if prefix else i['estimate']) for i in rs])
    u=np.array([float(i[prefix+'upper'])for i in rs])
    assert np.isfinite(y+m+u).all() and (u>=m).all()
    return dict(mae=np.mean(abs(y-m)),coverage=np.mean(y<=u),radius=u.mean(),pinball=np.maximum(.9*(y-u),-.1*(y-u)).mean())

def verify_internal():
    original={(r['tag'],r['image'],r['cell']):r for r in rows(cells/'results/cells.csv')}
    for tag in ('unet','starter'):
        a=get(here/'results'/(tag+'.json'))['all']
        archive=rows(here/'results'/(tag+'.csv'))
        by=defaultdict(list)
        for r in archive:
            o=original[tag,r['image'],r['cell']]
            assert o['candidate']=='1' and r['exact']==o['exact'] and r['group']==o['group']
            close(float(r['error']),float(o['smooth_err']))
            assert int(r['usable'])==int(int(r['exact'])==1 and float(r['error'])<=10)
            by[r['method']].append(r)
        assert len(by)==12
        for method,rs in by.items():
            assert len(rs)==len(set((r['image'],r['cell']) for r in rs))==a['n']
            unit=defaultdict(list);frame=defaultdict(list)
            for r in rs:
                unit[r['group']].append(r)
                frame[r['image']].append(r)
            for group in frame.values():
                group.sort(key=lambda i:(float(i['estimate']),int(i['center'])))
                assert [int(r['keep']) for r in group]==[int(j<(len(group)+1)//2) for j in range(len(group))]
            scores=[]
            for g,b in unit.items():
                m=calc(b)
                m['yield50']=statistics.mean(int(r['usable']) for r in b if int(r['keep']))
                for k,v in m.items():close(v,a['methods'][method]['groups'][g][k])
                scores.append(m)
            assert len(scores)==5
            for k in m:close(statistics.mean(s[k]for s in scores),a['methods'][method]['macro'][k])
        under=[r for r in by['full'] if float(r['upper'])<=10]
        print(tag,'checked',a['n'],'linked cells, 12 models, 5 compositions.',len(under),'low-risk calls,',sum(int(r['usable']) for r in under),'usable.')

def vec(z):
    return z[:,0,:2]-.25*z[:,1:,:2].sum(axis=1)
def verify_sto():
    folder=here/'transfer'
    ref=unpack(folder/'reference.npz')
    pre=get(folder/'sealed.json')['log']
    summary=get(folder/'summary.json')
    ra,rb=vec(ref['pa'][ref['ia']]),vec(ref['pb'][ref['ib']])
    p90=np.quantile(np.hypot(*(ra-rb).T)*15.625,.9)
    close(p90,get(folder/'reference.json')['p90_pm'])
    assert len(ra)==501 and p90>5 and np.quantile(np.hypot(*ra.T)*15.625,.9)<10
    for label,v in [('A',ra),('B',rb)]:
        for tag in ('unet','starter'):
            key=label+'_'+tag
            rs=rows(folder/(key+'.csv'))
            for i in [0,5,10,15,20]:
                k=tag+'-'+str(i)
                path=folder/(k+'.npz')
                assert digest(path)==pre[k]['hash']
                z=unpack(path)
                values=vec(z['v'][z['filtered'][z['ix']]])
                ix={int(a):j for j,a in enumerate(z['ix'])}
                for r in (r for r in rs if r['image']=='STO'+str(i)):
                    j=ix[int(r['center'])]
                    close(float(r['smooth_err']),np.linalg.norm(values[j]-v[int(r['cell'])])*15.625)
                    for m in summary[key]['methods']:
                        close(float(r[m+'_pm']),z[m][j,0]);close(float(r[m+'_upper']),z[m][j,1])
            for m,results in summary[key]['methods'].items():
                for x,d in calc(rs,'smooth_err',m+'_').items():close(d,results[x])
            print(key,'checked all',len(rs),'queries against sealed predictions and fitted vectors.')
if __name__=='__main__':
    check();verify_internal();verify_sto()
