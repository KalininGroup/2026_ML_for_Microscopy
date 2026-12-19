"""Verify sealed scalar aggregate evidence and reproduce the fixed decisions. Stdlib only."""
from pathlib import Path
from math import isfinite,isclose,fsum,exp,lgamma,log,log1p
import argparse,csv,hashlib,json,io
ROOT=Path(__file__).resolve().parent
TERMINAL='647d672acdbee7a4e8564670e71e2b1bd749d214861b12f48ef0265166050117'
SETTINGS=('default','low2','low5','mid15','high50','null15','faint50')
MIX={'demo':SETTINGS[1:],'all_seven':SETTINGS}
SCOPES=(*SETTINGS,*MIX)
FIXED=tuple(f'{label}{n}' for label in ('arithmetic','pooled','weighted') for n in (4,8,16))
FROZEN='wait compact projection generous quadratic guarded rescue rescue_bright boost capacity union'.split()
METHODS=(*FIXED,'starter',*FROZEN,'wait48','projection48','static48','pooled48')
P='projection48'
def payload(name,expected):
    p=ROOT/name
    assert p.resolve()==p and p.is_file(),name
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==expected,name
    return b.decode('utf-8')
def manifest(name,h):
    lines=payload(name,h).splitlines()
    pins={n:d for d,n in (r.split('  ',1) for r in lines)}
    assert len(lines)==len(pins)
    return pins
def number(t):
    if t=='':return None
    if t in ('True','False'):return t=='True'
    if t.lstrip('-').isdigit():return int(t)
    try:x=float(t)
    except ValueError:return t
    assert isfinite(x)
    return x
def ratio(a,b):return a/b if b else None
def eq(a,b):
    if a is None or b is None:assert a is b,(a,b)
    else:assert isclose(a,b,abs_tol=2e-10,rel_tol=2e-10),(a,b)
def upper(k,n,p):
    if n==0:assert p is None
    elif k==n:eq(p,1.)
    else:
        assert 0<p<1
        # The one-sided 95% upper endpoint solves Pr(X<=k | n,p) = .05.
        terms=(exp(lgamma(n+1)-lgamma(j+1)-lgamma(n-j+1)+j*log(p)+(n-j)*log1p(-p)) for j in range(k+1))
        eq(fsum(terms),.05)
def verify():
    top=manifest('terminal.txt',TERMINAL)
    sub=manifest('analysis.txt',top['analysis.sha256'])
    def data(name):
        f='aggregates/'+name
        return payload(f,sub[f])
    def table(name,keys):
        out={}
        for t in csv.DictReader(io.StringIO(data(name+'.csv'))):
            key=tuple(t[a] for a in keys.split())
            assert key not in out,key
            out[key]={k:number(v) for k,v in t.items()}
        return out
    s=table('summary','setting method')
    info=table('information','setting look')
    ranges=table('intervals','setting reference metric')
    paired=table('paired','setting reference')
    timings=table('software','setting arm')
    stops=table('steps','setting arm look reason')
    verdict=json.loads(data('decision.json'))
    assert set(s)==set(timings)=={(g,a) for g in SCOPES for a in METHODS}
    assert set(paired)=={(g,a) for g,a in s if a!=P}
    assert set(ranges)=={(g,a,k) for g,a in paired for k in ('frame_saving','issue_delta','correct_delta','robust_delta')}
    assert set(info)=={(g,str(n)) for g in SCOPES for n in (4,8,16)}
    for (g,a),r in s.items():
        n,i,b,w,v,h=[r[k] for k in ('attempts','issued','frames','wrong','vulnerable','coverage_n')]
        assert n==600*len(MIX.get(g,[g])) and 0<=w<=v<=i<=n and 0<=h<=i
        assert r['refused']==n-i and r['correct']==i-w and r['robust']==i-v
        assert 2*n<=b<=32*n and b==2*r['object_frames']==2*r['reference_frames']
        for k,x,y in [('issue_rate',i,n),('wrong_per_attempt',w,n),('wrong_per_issue',w,i),
                      ('vulnerable_per_attempt',v,n),('vulnerable_per_issue',v,i),('coverage_per_issue',h,i),
                      ('coverage_per_attempt',h,n),('frames_per_issue',b,i),('frames_per_correct',b,i-w),
                      ('correct_per_1000',1000*(i-w),b),('robust_per_1000',1000*(i-v),b)]:
            eq(r[k],ratio(x,y))
        if a in FIXED:
            assert i==n and b==n*2*(4,8,16)[FIXED.index(a)%3]
        parent='wait' if a in FROZEN else 'wait48' if a in ('wait48','projection48','static48','pooled48') else None
        assert r['parent']==parent
        if parent:
            o=s[g,parent]['issued'];m=o-i
            assert o>=i and r['opportunities']==o and r['lost']==m
            eq(r['miss_fraction'],ratio(m,o))
        else:assert r['lost'] is None and r['opportunities'] is None
        if g in SETTINGS:
            upper(w,i,r['wrong_upper95']);upper(v,i,r['vulnerable_upper95'])
            upper(n-i,n,1-r['issue_lower95'])
            assert r['risk_pass']==bool(i and r['wrong_upper95']<=.02 and r['vulnerable_upper95']<=.05)
            if parent:
                upper(m,o,r['miss_upper95'])
                assert r['opportunity_pass']==bool(o and r['miss_upper95']<=.02)
        else:
            for k in ('issued','frames','wrong','vulnerable','coverage_n','object_counts_px','reference_counts_px'):
                eq(r[k],sum(s[l,a][k] for l in MIX[g]))
            for k in ('width_rad','scalar_mae_issued','scalar_mae_all','phase_issued','vector_gradient_issued','phase_all','vector_gradient_all'):
                den='attempts' if k.endswith('_all') else 'issued'
                eq(r[k],ratio(sum(s[l,a][den]*(s[l,a][k] or 0) for l in MIX[g]),r[den]))
        for k in ('width_rad','scalar_mae_issued','phase_issued','vector_gradient_issued'):
            assert (r[k] is None)==(not i)
        if a!='starter' and not a.startswith('arithmetic'):
            eq(r['width_rad'],.06 if i else None)
            assert h==i-w
        bucket=[x for (l,t,_,_),x in stops.items() if l==g and t==a]
        assert sum(x['n'] for x in bucket)==n and sum(x['issued'] for x in bucket)==i
        assert all(x['frames']==2*x['look']*x['n'] and (not x['issued'] or x['look'] in (4,8,16)) for x in bucket)
        assert sum(x['frames'] for x in bucket)==b
        clock=timings[g,a]
        assert clock['n']==16*len(MIX.get(g,[g]))
        for k in ('cpu','wall'):eq(clock[k+'_total_s'],clock[k+'_mean_ms']*clock['n']/1000)
        assert 2*clock['n']<=clock['frames']<=32*clock['n']
    for g in SCOPES:
        for n in (4,8,16):
            r=info[g,str(n)]
            assert r['n']==s[g,P]['attempts'] and r['low']<=r['median']<=r['high']
            assert r['low']<=r['mean']<=r['high'] and 0<=r['passed64']<=r['passed48']<=r['n']
            for gate in (48,64):
                k='passed'+str(gate)
                if r['high']<gate:assert r[k]==0
                if r['low']>=gate:assert r[k]==r['n']
                if g in MIX:assert r[k]==sum(info[l,str(n)][k] for l in MIX[g])
        for k in ('issued','frames','object_frames','reference_frames'):
            assert s[g,P][k]==s[g,'pooled48'][k]
        assert s[g,P]['wrong']<=s[g,'wait48']['wrong']
    for (g,b),r in paired.items():
        p,o=s[g,P],s[g,b]
        n=p['attempts']
        assert n==r['attempts']==r['common']+r['gains']+r['losses']+r['neither']
        assert p['issued']==r['common']+r['gains'] and o['issued']==r['common']+r['losses']
        assert r['saved_frames']==o['frames']-p['frames']
        for k,z in [('frame_saving',r['saved_frames']/o['frames']),('issue_delta',(p['issued']-o['issued'])/n),
                    ('correct_delta',(p['correct']-o['correct'])/n),('robust_delta',(p['robust']-o['robust'])/n)]:
            q=ranges[g,b,k]
            if k!='robust_delta':eq(r['nominal_gain' if k=='correct_delta' else k],z)
            eq(q['value'],z)
            assert q['reps']==10000 and q['lower']<=q['upper']
    def meets(g):
        t=s[g,P]
        return dict(issue=t['issue_lower95']>=.90,wrong=bool(t['issued'] and t['wrong_upper95']<=.02),
                    vulnerability=bool(t['issued'] and t['vulnerable_upper95']<=.05),
                    wait_retention=t['opportunity_pass'])
    base=meets('default')
    base['absolute_gain']=paired['default','wait']['nominal_gain']>=.5
    base['positive_gain_lower']=ranges['default','wait','correct_delta']['lower']>0
    assert verdict['components']==base and verdict['primary']==all(base.values())
    groups={g:meets(g) for g in SETTINGS[1:] if s[g,'wait48']['issued']>0}
    tests=dict(high=all(meets('high50').values()),all_eligible_settings=all(all(v.values()) for v in groups.values()),
               ten_percent=10*paired['demo','wait48']['saved_frames']>=s['demo','wait48']['frames'],
               lower=ranges['demo','wait48','frame_saving']['lower']>0,
               count_invariant=s['demo',P]['wrong']<=s['demo','wait48']['wrong'])
    assert verdict['demo']==all(tests.values()) and verdict['demo_components']==tests and verdict['settings_with_wait48']==groups
    eligible=[a for a in FIXED if s['default',a]['risk_pass']]
    best=min(eligible,key=lambda a:(s['default',a]['frames'],s['default',a]['wrong'],a),default=None)
    assert eligible==verdict['default_eligible_fixed'] and best==verdict['cheapest_default_fixed']
    advantage=bool(best and all(base.values()) and 20*paired['default',best]['saved_frames']>=s['default',best]['frames'] and ranges['default',best,'frame_saving']['lower']>0)
    assert verdict['default_fixed_superiority']==advantage
    assert verdict['physical_authorization'] is False
    print('Verified seven aggregate files,',len(s),'summary rows,',len(stops),'stop groups,',len(paired),'contrasts and',len(ranges),'interval point estimates.')
    print('Default availability',verdict['primary'],'default fixed-method saving',advantage,'six-setting comparison',verdict['demo'])
    return s
def main():
    if not __debug__:raise RuntimeError('Assertions required.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting',choices=SCOPES,default='default')
    g=parser.parse_args().setting
    table=verify()
    print('Setting',g)
    print('Method               Issued  Wrong  Vulnerable  Frames   Wrong/issued')
    for a in METHODS:
        t=table[g,a]
        val=t['wrong_per_issue']
        cond=f'{100*val:.2f}%' if val is not None else 'undefined'
        print(f"{a:20s} {t['issued']:6d} {t['wrong']:6d} {t['vulnerable']:11d} {t['frames']:7d} {cond:>13s}")
if __name__=='__main__':main()
