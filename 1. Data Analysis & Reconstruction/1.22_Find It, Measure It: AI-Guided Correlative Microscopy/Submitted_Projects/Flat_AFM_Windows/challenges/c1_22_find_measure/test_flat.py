"""Test of the flat plan. Rule written before running: from the windows the plan measured, predict the roughness of the flat windows it SKIPPED (same material, size >= median, with AFM).
Score: share within a factor 1.5, and typical error factor. Rivals: one value for the field from as many random flat windows; same number of random windows of the same size anywhere in the AFM field."""
import sys,os,json,numpy as np
sys.path.insert(0,sys.argv[1])
import find,describe,learn,flat
from stage import Stage
rng=np.random.default_rng(0);out={}
for n in ("brass","polymer_fine","polymer_broad","wire_60um","wire_700um"):
    s=Stage(n,log=os.devnull);d=find.load(s);O,X=find.objects(d);describe.describe(O,d,X);learn.priors(O,X,d);learn.update(O,learn.alike(O),1.0)
    P=flat.Flat(s,O,X,d).run();r=P.result();print('##',n,r['flat_windows'],'windows; measured',r['measured'],'time',r['time_s'],'s; blur',r['mixed_by_blur'],'no eds',r['no_eds'],'different',[(w['side_um'],w['share']) for w in r['different']][:8])
    t=Stage(n,log=os.devnull);E=[];R1=[];R2=[];N=[];allr=[];tm=0
    cache={}
    for k,ws in P.groups.items():
        o,side=flat.order(ws)
        p=P.plan[k];print('   ',k,p['flat_windows'],'side',side,[g['rms_nm'] for g in p['measured']],p['verdict'])
        if not P.has_afm: continue
        done={(g['row'],g['col']) for g in p['measured']}
        for w in o:
            q=flat.read(t,w,side)
            if q: cache[(w['row'],w['col'])]=(k,q['rms_nm'],side,w,(w['row'],w['col']) in done);tm+=q['time_s']+30
    if cache:
        al=list(cache.values())
        for k,p in P.plan.items():
            if not p['measured']:continue
            m=len(p['measured']);te=[a for a in al if a[0]==k and not a[4]]
            # anywhere: random squares of the same side
            S=p['square_um'];h=int(round(S/max(s.px)/2))
            rv=[]
            while len(rv)<60:
                y,x=rng.integers(h+1,999-h,2);q=flat.read(t,dict(half=h,x_um=(x-h)*s.px[0],y_um=(y-h)*s.px[1]),S)
                if q:rv.append(q['rms_nm'])
            for a in te:
                E.append(abs(np.log(a[1]/p['roughness_nm'])));N.append(k)
                R1.append([abs(np.log(a[1]/np.exp(np.mean(np.log(rng.choice([b[1] for b in al if b is not a],m)))))) for _ in range(200)])
                R2.append([abs(np.log(a[1]/np.exp(np.mean(np.log(rng.choice(rv,m)))))) for _ in range(200)])
    if E:
        E,R1,R2,N=np.array(E),np.array(R1),np.array(R2),np.array(N);L=np.log(1.5)
        res=dict(skipped=len(E),within=float((E<L).mean()),typical=float(np.exp(np.median(E))),within_any_flat=float((R1<L).mean()),within_anywhere=float((R2<L).mean()),time_plan_s=P.time,time_all_flat_s=tm,measured=r['measured'],per={k:[int((N==k).sum()),float((E[N==k]<L).mean()),float((R1[N==k]<L).mean()),float((R2[N==k]<L).mean())] for k in dict.fromkeys(N.tolist())});out[n]=res;print('   TEST',json.dumps(res))
json.dump(out,open(sys.argv[2],'w'),indent=1)
