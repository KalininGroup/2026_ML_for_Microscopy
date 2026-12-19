"""Check a corrected projection using full-precision fitting and no cross-grid memoization."""
from pathlib import Path
import numpy as np
import argparse,hashlib,json,sys
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--src',type=Path,required=True)
    parser.add_argument('--support',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',type=int,default=1)
    parser.add_argument('--reference',type=Path,required=True)
    a=parser.parse_args()
    sys.path.insert(0,str(a.src))
    from chreal.panels import PANELS,load_panel
    from chreal.library import Library,add_run,add_qmc
    from chreal.realfit import CONFIG,select,make_search,blocks,bootstrap,summarise
    from portfit import Directions,fit_proj
    lib=Library()
    ref=Library(names=[])
    lmf=add_run(ref,a.support/'temperatures/th105_e06_r8_T116/spectrum.npz','lmf',1.05,6.,.8)
    hf,hf2=[add_run(ref,a.support/('orbitals/th105_e06_r8_'+name+'_T116/spectrum.npz'),name,1.05,6.,.8) for name in ('HF','HF2')]
    qmc=add_qmc(ref)
    labels=lib.labels()
    meta=json.loads(a.reference.read_text())
    charged={}
    grids=set()
    neq=shift=0
    for it in lib.items:
        v=it['nu']
        k=(len(v),float(v[0]),float(v[-1]))
        grids.add(np.asarray(v,'<f8').tobytes())
        if k not in charged:charged[k]=v
        diff=abs(v-charged[k])
        neq+=int(diff.max()>0.)
        shift+=int(diff.max()>1.e-6)
    answer=dict(candidates=len(lib),legacy_keys=len(charged),exact_keys=len(grids),
                old_conflicts=neq,substantive_conflicts=shift,ref_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                panels={})
    print(answer,flush=True)
    class Direct(Directions):
        def __call__(self,*args):
            self.cache.clear()
            return super().__call__(*args)
    for ds,pn in PANELS:
        p=load_panel(ds,pn)
        bias,gate,X,nu=select(p)
        S=make_search(p,bias,gate)
        direct=Direct(ref,lmf,[(qmc,'total'),(hf,'fc'),(hf2,'fc')],S.T_K,S.V_mod)
        fit=fit_proj(lib,S,X,direct,device=a.device,dtype=np.float64,topk=CONFIG['topk'])
        col,tot=fit['tk_col'][:,0],fit['tk_tot'][:,0,0]
        freq,_=bootstrap(col,blocks(nu,CONFIG['block_nu']),CONFIG['n_boot'],CONFIG['seed'])
        summary=summarise(labels,freq,tot)
        v=meta['panels'][p['key']]['proj_all']
        row=dict(theta_eps_ratio=np.array(summary['mean']).tolist(),delta=(np.array(summary['mean'])-v['mean']).tolist(),
                 max_score_delta=float(np.max(abs(tot-v['total']))),
                 winning_index=int(np.argmin(tot)),reference_winner=int(v['best_index']))
        print(p['key'],row,flush=True)
        answer['panels'][p['key']]=row
        a.out.with_suffix('.partial').write_text(json.dumps(answer,indent=2,allow_nan=False)+'\n')
    a.out.with_suffix('.partial').replace(a.out)
if __name__=='__main__':main()
