"""Gates V1-V4 and rules T2-T4 from saved planes. No abTEM. Usage: python -E -B gates118.py"""
import json,sys
from pathlib import Path
import numpy as np
import analyze118 as an
from readout import a as LAT,pixel
here=Path(__file__).resolve().parent;SEEDS=(118001,118002,118003,118004);T=an.T3;NM=an.NM;PIX=pixel[0]
def load(d,n,s,k):return np.load(here/d/('%s-%d-%d.npz'%(n,s,k)))['planes']
def D(tile,axis):return an.disp(tile,axis).mean(0)          # (dx,dy) pm, mean of four phases
def block_table(d,k,pairs):
    """per block: null reading, and for each pair the gain and pair-mean displacement, by thickness"""
    out=dict(null=[],gain={p:[] for p in pairs},mean={p:[] for p in pairs})
    for s in SEEDS:
        N=load(d,'null',s,k);out['null'].append([D(N[i],0) for i in range(8)])
        for p in pairs:
            P,M,dd,ax=an.PAIRS[p];A,B=load(d,P,s,k),load(d,M,s,k);g=[];m=[]
            for i in range(8):
                x,y=D(A[i],ax),D(B[i],ax);g.append((x[ax]-y[ax])/(2*dd));m.append((x[ax]+y[ax])/2)
            out['gain'][p].append(g);out['mean'][p].append(m)
    return {k_:(np.array(v) if k_=='null' else {p:np.array(x) for p,x in v.items()}) for k_,v in out.items()}
def stats(g):
    m=g.mean(0);se=g.std(0,ddof=1)/np.sqrt(len(g));return m,se,m-T*se,m+T*se
def row(label,v,f='%8.3f'):print('  %-22s'%label+''.join(f%x for x in v))
def flags(label,ok):print('  %-22s'%label+''.join('%8s'%('pass' if x else 'FAIL') for x in ok))
res=dict(nm=NM)
print('thickness nm          '+''.join('%8.1f'%t for t in NM))
st=json.loads((here/'static'/'gains.json').read_text())
pairs=list(an.PAIRS)
t4=block_table('thermal',4,pairs);t8=block_table('thermal',8,pairs)
# V1
v1s=np.array([np.hypot(*n) for n in st['null']])<0.5
nsd=t4['null'].std(0,ddof=1)                                   # (8,2)
v1={}
for p in pairs:
    ax=an.PAIRS[p][3];diff=(t4['mean'][p]-t4['null'][:,:,ax]).mean(0);v1[p]=np.abs(diff)<=nsd[:,ax]
print('V1 static null < 0.5 pm');flags('static null',v1s)
print('V1 thermal pair mean against null spread');[flags(p,v1[p]) for p in pairs]
# V2
jm,jse,jlo,jhi=stats(t4['gain']['joint10']);v2tol=np.abs(jm-1)<=0.05;v2int=(jlo<=1)&(jhi>=1)
print('V2 whole-column control, 4 configs');row('gain',jm);row('se',jse);flags('within 0.05 of 1',v2tol);flags('interval covers 1',v2int)
# V2a analytic rung matched to each plane's contrast
nullmean=np.mean([load('thermal','null',s,4) for s in SEEDS],0);v2a=[]
y,x=np.indices((160,160))
def analytic(u,v,d,b,r):
    def spot(dx,dy,scale):
        X=((u-dx+.5)%1-.5)*LAT;Y=((v-dy+.5)%1-.5)*LAT;return (1+(X*X+Y*Y)/scale**2)**(-2)
    return b/(1-b)+spot(0.,0.,39)+r*spot(.5+d/LAT,.5,34)
for i in range(8):
    tile=nullmean[i];lo=tile.min();b=lo/tile.max();r=(tile[16,16]-lo)/(tile[0,0]-lo);g=[]
    for phase in range(4):
        rng=np.random.default_rng(1181600+phase);origin=79.5+rng.uniform(-.5,.5,2);u,v=(x-origin[0])*PIX/LAT,(y-origin[1])*PIX/LAT
        rd=[]
        for d in(10,-10):
            im=analytic(u,v,d,b,r);im=np.maximum(0.,im)/im.max()
            rd.append(np.nanmean(an.score(an.gaussian(im),an.refs(0,0,origin,PIX),PIX),0)[0])
        g.append((rd[0]-rd[1])/20)
    v2a.append((np.mean(g),b,r))
v2a=np.array(v2a);v2aok=np.abs(v2a[:,0]-1)<=0.02
print('V2a analytic rung at matched contrast');row('gain',v2a[:,0]);row('background b',v2a[:,1]);row('Ti-O/Sr ratio r',v2a[:,2]);flags('within 0.02 of 1',v2aok)
# V3
g4=stats(t4['gain']['Ti10']);g8=stats(t8['gain']['Ti10']);d3=abs(g4[0][0]-g8[0][0])
print('V3 Ti-only 10 pm at 3.1 nm: 4 configs %.3f, 8 configs %.3f, difference %.3f -> %s'%(g4[0][0],g8[0][0],d3,'pass' if d3<0.02 else 'FAIL'))
row('|4 - 8| all planes',np.abs(g4[0]-g8[0]))
# V4
b5s=an.gains(lambda n:np.load(here/'box5-static'/(n+'.npz'))['planes'])[0]
ds=np.abs(np.array(b5s['Ti10'])-np.array(st['gain']['Ti10']))
b5=block_table('box5-thermal',4,['Ti10','joint10']);b5m,b5se,_,_=stats(b5['gain']['Ti10'])
dt=np.abs(b5m-g4[0]);comb=np.sqrt(b5se**2+g4[1]**2)
print('V4 box 5x5 against 3x3, Ti-only 10 pm');row('static 3x3',st['gain']['Ti10']);row('static 5x5',b5s['Ti10']);row('static |diff|',ds);flags('static < 0.03',ds<0.03)
row('thermal 3x3',g4[0]);row('thermal 5x5',b5m);row('thermal |diff|',dt);row('combined se',comb);flags('thermal < 0.03',dt<0.03)
row('5x5 joint gain',stats(b5['gain']['joint10'])[0])
valid_strict=v1s&v1['Ti10']&v2tol&v2int&v2aok&(ds<0.03)&(dt<0.03)
valid_tol=v1s&v1['Ti10']&v2tol&v2aok&(ds<0.03)&(dt<0.03)
print('VALID THICKNESSES');flags('as registered',valid_strict);flags('without interval clause',valid_tol)
# gains
print('THERMAL GAINS, 4 configs per block: mean, se, 95% interval')
summ={}
for p in pairs:
    m,se,lo,hi=stats(t4['gain'][p]);m8=stats(t8['gain'][p])[0];summ[p]=dict(mean=m.tolist(),se=se.tolist(),lo=lo.tolist(),hi=hi.tolist(),mean8=m8.tolist(),static=st['gain'][p])
    row(p+' static',st['gain'][p]);row(p+' thermal',m);row(p+' se',se);row(p+' lo',lo);row(p+' hi',hi);row(p+' 8 configs',m8)
# rules
ti=summ['Ti10'];t2=abs(ti['mean'][0]-0.50)<=0.10
print('T2 thermal Ti-only 10 pm at 3.1 nm = %.3f; within 0.10 of 0.50 -> %s'%(ti['mean'][0],'holds' if t2 else 'fails'))
t3=['under' if h<0.90 else ('withdraw' if l>=0.90 else 'inconclusive') for l,h in zip(ti['lo'],ti['hi'])]
print('T3 by thickness      '+''.join('%8s'%s[:8] for s in t3))
d4=np.array(t4['gain']['Ti20'])[:,0]-np.array(t4['gain']['Ti5'])[:,0];t4v=d4.mean()
print('T4 gain(20) - gain(5) at 3.1 nm = %.3f (se %.3f); > 0.10 -> %s'%(t4v,d4.std(ddof=1)/2,'holds' if t4v>0.10 else 'fails'))
add=summ['Ti10']['mean'][0]+summ['O10']['mean'][0]-summ['joint10']['mean'][0];opp=summ['opp10']['mean'][0]-(summ['Ti10']['mean'][0]-summ['O10']['mean'][0])
print('Thermal additivity at 3.1 nm (not a registered rule): Ti+O-joint %+.3f ; opp-(Ti-O) %+.3f'%(add,opp))
res.update(V1_static=v1s.tolist(),V1_thermal={p:v.tolist() for p,v in v1.items()},V2=dict(gain=jm.tolist(),se=jse.tolist(),tolerance=v2tol.tolist(),interval=v2int.tolist()),
 V2a=dict(gain=v2a[:,0].tolist(),background=v2a[:,1].tolist(),ratio=v2a[:,2].tolist(),ok=v2aok.tolist()),V3=dict(g4=g4[0].tolist(),g8=g8[0].tolist(),diff_3nm=float(d3)),
 V4=dict(static3=st['gain']['Ti10'],static5=b5s['Ti10'],thermal3=g4[0].tolist(),thermal5=b5m.tolist(),thermal5_se=b5se.tolist()),
 valid_as_registered=valid_strict.tolist(),valid_without_interval_clause=valid_tol.tolist(),gains=summ,T2=bool(t2),T2_value=ti['mean'][0],T3=t3,T4=float(t4v),T4_holds=bool(t4v>0.10),
 min_sites=min(an.SITES),null_block_sd_pm=nsd.tolist())
(here/'results.json').write_text(json.dumps(res,indent=1))
print('sites found per readout: min %d of 16'%min(an.SITES))
