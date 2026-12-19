"""Offline arithmetic checks on published aggregate scores. No acquisitions, optimizer, labels or external services."""
from pathlib import Path
import hashlib, csv, math, json, sys
D=Path(__file__).resolve().parent
def val(q):
    return json.loads((D/q).read_text(encoding='utf-8'))
def rows(q):
    with (D/'assessment'/(q+'.csv')).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def near(x,y):
    if not math.isclose(float(x),float(y),abs_tol=1e-11,rel_tol=1e-11):raise ValueError((x,y))
def sha(p):
    assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(D)
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if not __debug__:raise SystemExit("Verification requires Python assertions. Remove -O.")
    assert len(sys.argv)==1
    source=val('manifest.json')
    assert sha(D/'aggregate.sha256')==source['aggregate']
    assert sha(D/'complete.sha256')==source['complete']
    assert (source['aggregate']+'  aggregate.sha256') in (D/'complete.sha256').read_text().splitlines()
    files={'summary.csv','properties.csv','triples.csv','paired_triples.csv','classes.csv','contrasts.csv','adverse.csv','decision.json','costs.json'}
    for row in (D/'aggregate.sha256').read_text().splitlines():
        h,name=row.split('  ',1);assert Path(name).parent==Path('assessment') and sha(D/name)==h
        files.remove(Path(name).name)
    assert not files
    z={r['arm']:r for r in rows('summary')};triples=rows('triples')
    p=rows('properties');q=rows('paired_triples');adverse=rows('adverse')
    c=rows('classes');contrasts=rows('contrasts')
    assert len(z)==len(q)==8 and len(p)==416 and len(c)==63 and len(contrasts)==56 and len(adverse)==7
    assert len(triples)==12 and math.comb(63,3)==39711 and math.comb(62,2)==1891
    for name,r in z.items():
        rec=[w for w in p if w['arm']==name];assert len(rec)==len({w['parameter'] for w in rec})==52
        near(r['total'],.6*float(r['accuracy'])+.4*float(r['interval']))
        for a,b in [('accuracy','accuracy'),('interval','interval'),('total','component_score'),('mean_prior_scaled_halfwidth','halfwidth_prior')]:
            near(r[a],sum(float(v[b]) for v in rec)/52)
        near(r['height_mae_mm'],next(v['mae_native'] for v in rec if v['parameter']=='gun_deflector.z_mm'))
        for label in ('covered','tight','false_tight','well','coarse','unresolved'):
            assert int(r[label])==sum(int(v[label]) for v in rec)
        assert int(r['gun_covered'])==sum(int(v['covered']) for v in rec if v['parameter'].startswith('gun_deflector.'))
        assert int(r['columns'])==63 and int(r['properties'])==3276 and int(r['gun_n'])==189
        assert int(r['images'])==6426 and int(r['units'])==3213
        assert sum(int(r[k]) for k in ('well','coarse','unresolved'))==3276
        for v in (x for x in triples if x['arm']==name):
            assert sum(int(v[k]) for k in ('strict_first','shared_first','not_first'))==39711
            near(v['strict_fraction'],int(v['strict_first'])/39711)
            near(v['shared_fraction'],int(v['shared_first'])/39711)
            near(v['mean'],r['total'])
        b=next(x for x in q if x['arm']==name)
        assert sum(int(b[k]) for k in ('better','worse','tie'))==39711
        near(b['mean'],float(r['total'])-float(z['full']['total']))
        near(b['loss_fraction'],int(b['worse'])/39711)
        if name=='full':continue
        changes=next(x for x in adverse if x['comparator']==name)
        for key,up,down in [('height_over_5','new_height_over_5','recovered_height_over_5'),
            ('policy_failures','new_failures','corrected_failures'),('whole_covered','gained_whole','lost_whole'),
            ('false_tight','new_false_tight','removed_false_tight')]:
            assert int(z['full'][key])-int(r[key])==int(changes[up])-int(changes[down])
        for a,b in [('well','well'),('coarse','coarse'),('not','unresolved')]:
            assert sum(int(v['properties']) for v in c if v['comparator']==name and v['from_label']==a)==int(r[b])
            assert sum(int(v['properties']) for v in c if v['comparator']==name and v['to_full_label']==a)==int(z['full'][b])
    for n,size in [('four',4),('eight',8)]:
        panel=[t for t in triples if t['scope']==n]
        assert len(panel)==size
        shared=39711-sum(int(r['strict_first']) for r in panel)
        assert shared>=0 and 2*shared<=sum(int(r['shared_first']) for r in panel)<=size*shared
    more={'total':'total','accuracy':'accuracy','interval':'interval','coverage':'covered','whole_column':'whole_covered',
          'height_saved_mm':'height_mae_mm','narrower_halfwidth':'mean_prior_scaled_halfwidth'}
    for x in contrasts:
        metric=x['metric'];name=x['observed'];k=more[metric]
        sign=-1 if k in ('height_mae_mm','mean_prior_scaled_halfwidth') else 1
        denominator={'covered':3276,'whole_covered':63}.get(k,1)
        near(x['full_advantage'],sign*(float(z['full'][k])-float(z[name][k]))/denominator)
        if x['against']=='best_7':
            near(sign*float(z[name][k]),max(sign*float(v[k]) for a,v in z.items() if a!='full'))
        assert sum(int(x[k]) for k in ('wins','ties','losses'))==63
        assert float(x['lower'])<=float(x['upper'])
    v={(t['against'],t['metric']):t for t in contrasts}
    positive=lambda a,k:float(v[a,k]['lower'])>0
    d=val('assessment/decision.json')
    x=next(r for r in adverse if r['comparator']=='distance')
    safe=all(int(x[k])==0 for k in ['new_height_over_5','new_failures','lost_whole','new_false_tight'])
    main_ok=positive('distance','total') and positive('distance','height_saved_mm') and float(v['distance','total']['full_advantage'])>=.0005 and float(v['distance','height_saved_mm']['full_advantage'])>0
    assert d['primary_increment']==main_ok and d['no_new_harms_vs_distance']==safe
    assert d['current_increment']==(positive('no_current','total') and positive('no_current','height_saved_mm'))
    assert d['numerical_preference']==(safe and main_ok and positive('best_7','total'))
    charges=val('assessment/costs.json')
    assert charges['columns']==charges['server_exits_verified']==charges['metered_pairs']==63
    assert charges['images']==6426 and charges['units']==3213 and charges['cpu']<15100
    assert not charges['prior_supervisor_cpu_measured']
    near(charges['cpu'],charges['lane_sum']+charges['conservative_extra_seconds'])
    print('PASS aggregate manifest, eight arms, 416 property summaries, classes, costs, decisions and triple-count identities.')
    print('This does not recompute predictions, re-create calibration sets or recover the 63 private instrument-level scores.')
if __name__=='__main__':main()
