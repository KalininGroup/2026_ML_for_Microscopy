"""Reproduce the two fixed endpoints and the equal-sample-count field comparison."""
from pathlib import Path
import numpy as np
import sys,json,argparse
from statistics_pairs import aggregate,Library,cv_scores,evaluate,summarize_groups,effect,compact,cluster_stats,auc
from generate_profiles import write
FIELDS=('zoom','bias33','gate33','both33')
REPS={'primary':12,'common':12,'continuous':6,'curved':6,'noise':6}
def train_dir(root,kind):
    return root/('dev' if kind=='zoom' else 'fields_primary/'+kind)

def comparison(data,new,ref,level=.95):
    y=data['y'];g=data['group']
    main=effect(y,new,ref,g,level)
    by_template=effect(y,new,ref,data['source'])
    pooled=float(auc(y,new)-auc(y,ref))
    return dict(paired=main,template_sensitivity=by_template,pooled=pooled)

def summarize(P,root,stress,out):
    base=root/'confirm'/stress
    n=REPS[stress]
    summary={};scores={};obs=None;hashes=None
    for kind in FIELDS:
        folder=base/kind
        d=aggregate(P,folder,n)
        train=aggregate(P,train_dir(root,kind),2)
        assert train['config']['seed']==2631711 and train['config']['stress']=='primary'
        assert d['config']['seed']==87038341 and d['config']['stress']==stress and d['config']['kind']==kind
        records=[json.loads((folder/('r%03d'%i)/'done.json').read_text()) for i in range(n)]
        signature=[(f['source_sha256'],f['pool_sha256'],f['source']['loss_sha256']) for f in records]
        if obs is None:
            obs=d
            hashes=signature
        else:
            assert hashes==signature
            for key in ('y','group','source','target','drift','repeat'):assert np.array_equal(obs[key],d[key])
        Z=cv_scores(train,d)
        r=evaluate(d,Z)
        r['clock_seconds_target_only']=sum(f['target']['seconds'] for f in records)
        r['hardware_counts']=[sum(f['target']['workers'][j]['items'] for f in records) for j in range(4)]
        compact(stress+' '+kind,r)
        write(out/(stress+'_'+kind+'.json'),r)
        scores[kind]=Z[0]
        summary[kind]=dict(n=r['n'],methods={k:{'macro_auc':v['macro_auc']['mean'],'interval':v['macro_auc']['interval'],
                **{stat:v[stat] for stat in ['auc','fpr','tpr','fpr_zero','tpr_zero','selective']}}
              for k,v in r['methods'].items()},lambda_heldout=r['lambda_heldout'])
    contrasts={}
    for method in ['free','shared','adaptive','marginal16','logistic','align','official','deleted_free']:
        contrast={}
        for kind in FIELDS[1:]:
            level=.975 if stress=='common' and kind=='bias33' and method=='free' else .95
            contrast[kind]=comparison(obs,scores[kind][method],scores['zoom'][method],level)
        contrasts[method]=contrast
    z=scores['zoom']
    for u,v in [('free','shared'),('adaptive','free'),('free','nominal'),('free','align'),('free','official')]:
        contrasts[u+'-'+v]=comparison(obs,z[u],z[v],.975 if stress=='primary' and u=='free' and v=='shared' else .95)
    boundary=[]
    for i in range(n):
        labels=json.loads((base/'zoom'/('r%03d'%i)/'label.json').read_text())
        boundary+=labels
    ext=[l['pool_n_out'] for l in boundary]
    result=dict(stress=stress,reps=n,fields=summary,contrasts=contrasts,extent=dict(
                n_maps=len(ext),reservoir_gate_samples_per_map=129,outside=int(sum(ext)),
                any_outside=int(np.count_nonzero(ext)),worst_distance=float(max(x['pool_max_gap'] for x in boundary))))
    if stress in ('primary','common'):
        c=contrasts['free-shared'] if stress=='primary' else contrasts['free']['bias33']
        target=.02 if stress=='primary' else .05
        result['endpoint']=dict(effect=c,minimum=target,passes=bool(c['paired']['mean']>=target and c['paired']['interval'][0]>0))
        print('endpoint',stress,round(c['paired']['mean'],5),c['paired']['interval'],'positive',c['paired']['positive'],flush=True)
    write(out/('summary_'+stress+'.json'),result)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--arms',choices=list(REPS),nargs='+',default=list(REPS))
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    P=Library().labels()
    for arm in a.arms:summarize(P,a.root,arm,a.out)
if __name__=='__main__':main()
