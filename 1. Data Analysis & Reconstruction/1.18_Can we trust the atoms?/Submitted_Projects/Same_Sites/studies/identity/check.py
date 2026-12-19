"""Audit one scored run and verify archived hashes and budget/coverage denominators."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from methods import good
def main():
 lock=locked()
 for d in ('inputs','history'):
    if d=='inputs':
        for n,h in get(inputs/'HASHES.json')['files'].items():assert H(inputs/n)==h
 for record in ['trained','predictions','scored']:
    v=get(out/(record+'.json'));assert v['lock']==lock
    for p,h in v['files'].items():assert H(out/p)==h,p
 assert get(out/'scored.json')['started']>=get(out/'predictions.json')['at']
 assert H(out/'predictions.json')==get(out/'scored.json')['seal']
 curve=csvrows(out/'curves.csv')
 fields=csvrows(out/'counts.csv')
 report=get(out/'metrics.json')
 for ds in sets[1:]:
    for tag in tags:
        rec=report[ds+'/'+tag]['primary']
        pred=readnp(out/ds/(tag+'-ranks.npz'));lab=readnp(out/ds/(tag+'-scoring.npz'))
        assert np.array_equal(pred['cut'],lab['cut'])
        c=pred['cut'];n=np.diff(c)
        assert np.all(n==[int(r['linked'])for r in fields if r['ds']==ds and r['tag']==tag])
        assert rec['candidates']==int(c[-1])
        assert not np.any(lab['same']&~lab['sites'])
        assert not np.any(good(lab)&~lab['adjacent'])
        subset=[r for r in curve if r['dataset']==ds and r['tag']==tag]
        for m in rec['hits']:
            if m=='uniform':continue
            rank=pred[m]
            assert len(rank)==len(good(lab))
            flat=np.repeat(c[:-1],n)+rank-1
            assert np.array_equal(np.sort(flat),np.arange(len(rank)))
            for r in (r for r in subset if r['method']==m):
                k=np.ceil(n*int(r['budget_pct'])/100).astype(int)
                ix=rank<=np.repeat(k,n)
                assert ix.sum()==k.sum()==int(r['accepted'])
                assert good(lab)[ix].sum()==int(r['usable'])
                assert int(r['raw_two'])>=int(r['adjacent'])>=int(r['identity'])>=int(r['usable'])
                if int(r['budget_pct'])==50:assert rec['hits'][m]==int(r['usable'])
                if int(r['budget_pct'])==100:assert ix.all()
        assert np.allclose([float(r['usable']) for r in subset if int(r['budget_pct'])==100],good(lab).sum())
        print(ds,tag,'fields',len(n),'linked',n.sum(),'empty',sum(n==0))
 for ds in ['experimental','synthetic','wei','blur']:
    for tag in tags:
        old=next(r for r in csvrows(root/'history/summary.csv') if r['dataset']==ds and r['detector']==tag)
        rr=[r for r in fields if r['ds']==ds and r['tag']==tag]
        for read in ('raw','smooth'):
            for k in ('tp','fp','fn'):
                col=read+'_'+k
                assert sum(int(x[col])for x in rr)==int(old[col])
            total=sum(float(x[read+'_total_distance_px']) for x in rr)
            assert np.isclose(total/int(old[read+'_tp']),float(old[read+'_mean_error_px']),atol=1.e-7)
 print('All checks passed:',lock)
if __name__=='__main__':main()
