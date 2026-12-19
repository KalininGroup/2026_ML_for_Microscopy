"""Read-only checks on the locked experiment, including deliberately adverse tests."""
from replay import *
from reliable_sem.core import Replay
def run():
    df=pd.read_csv(R/'roi_results.csv')
    cmp=pd.read_csv(R/'comparison.csv').set_index('policy')
    a=cmp.loc['Directional'];old=cmp.loc['v4.5']
    sub=pd.read_csv(R/'specimen.csv')
    s=lambda key:sub[sub.policy==key].sort_values('group').reset_index(drop=True)
    assert len(df)==12*len(cmp)
    # Refuse labels or a high view during a low-only decision, with actual images.
    ds=Dataset('data/processed'); count=0
    for h,tr,te in ds.folds():
        assert not set(r['roi'] for r in tr)&set(r['roi'] for r in te)
        for r in te:
            obs=[]
            def only(k,v):
                assert v==B and not obs
                obs.append(v);return ds.image(k,v)
            rep=Replay(r,only,r['views'][B]['dwell_s']*1e6*1024**2)
            rep.request(B);rep.request(B)
            try:rep.request(H)
            except ValueError:pass
            else:raise AssertionError('Budget bypass')
            assert obs==[B]
            count+=1
    traj=json.loads((R/'trajectories.json').read_text())
    inner=pd.read_csv(R/'training.csv')
    assert ((inner.held!=inner.validation)&(inner.held!=inner.fit)&(inner.validation!=inner.fit)).all()
    permit=json.loads((R/'licenses.json').read_text())
    for r in traj:
        assert r['requested'][0]==B and len(r['requested'])<=2
        if r['policy']=='Licensed' and len(r['requested'])>1:assert permit[r['specimen']]['enabled']
        if r['policy'] in ('Directional','Licensed','Retry','Net','Donors','Joint'):
            rule={'Net':'net','Donors':'donor','Joint':'joint'}.get(r['policy'],'directional')
            if r['first']=='Acquire':
                assert r['low'][rule]>T and r['requested']==[B,H]
                assert (r['action']=='Accept')==(r['high'][rule]<=T)
            else:
                assert r['requested']==[B] and (r['action']=='Accept')==(r['low'][rule]<=T)
    for r in df.itertuples():
        if pd.notna(r.fp) and r.policy!='v4.5':assert np.isclose(r.bias,r.fp_pp-r.fn_pp,atol=1e-7)
    assert s('fitted_quality_gate_abstain').accepted_mae.isna().sum()==2 and cmp.loc['fitted_quality_gate_abstain','wrong']==1
    assert np.allclose([a.mae,a.iou,a.hit,old.correct,old.wrong],[5.329195658,.7304651,8,4,2])
    batch=pd.read_csv(R/'budgets.csv')
    assert len(batch)==105 and batch.groupby('budget').cost.std().max()<1e-5
    # Exact rule components rather than a weighted score.
    primary=dict(at_least_six=a.correct+a.wrong>=6,more_correct=a.correct>old.correct,
        fewer_wrong=a.wrong<old.wrong,all_specimens=a.folds_reporting==3,
        no_fold_more_wrong=all(s('Directional').wrong<=s('v4.5').wrong),
        no_more_cost=a.cost<=old.cost,no_higher_accepted_mae=a.accepted_mae<=old.accepted_mae)
    net=cmp.loc['Net'];joint=cmp.loc['Joint'];L=cmp.loc['Licensed']
    curve=pd.read_csv(R/'risk_coverage.csv')
    checks=dict(guarded_regions=count,decision_paths=len(traj),inner_paths=len(inner),primary=primary,
        primary_pass=all(primary.values()),H1_directional_beats_net=a.wrong<net.wrong and a.correct>=max(4,net.correct/2),
        H2_donor_sufficient=cmp.loc['Donors'].wrong==0 and cmp.loc['Donors'].correct>0,
        H2_useful_veto=joint.wrong<a.wrong and joint.correct>=a.correct,
        H3_paid_benefit=L.additional_correct>0 and L.additional_wrong==0 and L.damage==0,
        beyond_proxy=curve[(curve.score=='directional')&(curve.k==2)].correct.item()>cmp.loc['OldCallsLR'].correct)
    dump(R/'tests.json',checks)
    print((R/'tests.json').read_text())
if __name__=='__main__':run()
