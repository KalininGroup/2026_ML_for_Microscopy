"""Check the frozen equations against the saved per-map decisions without a GPU."""
from pathlib import Path
import argparse,hashlib,json,math,statistics
mean=statistics.mean
def diff(x,y):
    if not math.isclose(x,y,rel_tol=0,abs_tol=1.e-10):raise ValueError((x,y))
def main(root,verify):
    def get(name):return json.loads((root/(name+'.json')).read_text())
    summary=get('summary')
    records=get('real_label_free')['panels']
    for key,h in summary['sha256_inputs'].items():assert hashlib.sha256((root/key).read_bytes()).hexdigest()==h
    truth={'wong2020':1.06,'oh2021':1.13}
    assert len(records)==4
    double=get('double')
    assert double['ref_sha256']==hashlib.sha256((root/'real_label_free.json').read_bytes()).hexdigest()
    dmax=0.
    for key,d in double['panels'].items():
        assert d['winning_index']==d['reference_winner']==records[key]['proj_all']['best_index']
        for u,v in zip(d['theta_eps_ratio'],records[key]['proj_all']['mean']):diff(u,v)
        dmax=max(dmax,d['max_score_delta'])
    assert len(double['panels'])==4 and dmax<2.e-7
    score=summary['scored']
    controls=[get(f'controls_panel{i}')for i in range(4)]
    pairs=[get(f'k3_panel{i}')for i in range(4)]
    for k in range(4):
        assert len(controls[k]['records'])==21 and len(pairs[k]['records'])==16
        assert controls[k]['panel']==pairs[k]['panel'] and controls[k]['panel'] in records
    allsim=[r for c in controls for r in c['records']]
    swap=[r for c in pairs for r in c['records']]
    assert len(set((r['field'],*r['truth'])for r in swap))==16
    def error(r,method,j=0):return abs(r['truth'][j]-r['est'][method]['mean'][j])
    for m in ['plain','proj_all','plac_all']:
        loss=mean(abs(z[m]['mean'][0]-truth[k.split('/')[0]]) for k,z in records.items())
        diff(loss,score['methods'][m]['mae'])
        diff(mean(error(r,m)for r in allsim if r['kind']=='offgrid'),summary['K1_retention'][m]['mae'])
    for k,methods in {'plain':['plain']*3,'projected':['proj_hf','proj_q','proj_q'],'placebo':['plac_hf','plac_q','plac_q']}.items():
        errors=[mean(error(r,m)for r in allsim if r['kind']==t+'_total')for t,m in zip(['qmc','hf','hf2'],methods)]
        diff(mean(errors),summary['K2_held_out_solver']['mean_abs_over_tests'][k])
    tab=get('k3_summary')
    for m,stat in tab['by_variant'].items():
        diff(mean(error(r,m)for r in swap),stat['mae'])
        diff(mean(error(r,m,1)for r in swap),stat['mae_eps'])
        xs=[r['truth'][0]for r in swap];ys=[r['est'][m]['mean'][0]for r in swap]
        diff(statistics.covariance(xs,ys)/statistics.variance(xs),stat['slope'])
    assert not tab['gate_G4'] and score['verdict']=='ABSTAIN' and score['coverage']==0.
    detail={}
    for s in ('HF','HF2'):
        detail[s]={m:mean(error(r,m,1)for r in swap if r['field']==s)for m in tab['by_variant']}
    ans=dict(n_main=len(allsim),n_other=len(swap),max_loss_error=dmax,decision=score['verdict'],
             rejected=score['failing']+['G4'],epsilon_mae=detail)
    if verify: assert get('review')==ans
    else:(root/'review.json').write_text(json.dumps(ans,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(ans)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    main(a.folder,a.verify)
