"""Gain with and without a Gaussian filter, from saved renders. NumPy and SciPy only. Usage: python -E -B smooth118.py"""
import json,hashlib,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;phys=here.parent/'physics-118'
L=json.loads((here/'protocol.lock.json').read_text());assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==L['sha256']['PROTOCOL.md']
sys.path.insert(0,str(phys));from readout import fourier,gaussian,refs,score,a,pixel   # readout only: analyze118 and gates118 write files
PIX=pixel[0];T3=3.182;NM=[round(3.124*k,1) for k in range(1,9)];SEEDS=(118001,118002,118003,118004)
SIG={'none':0.,'literal':15.625,'matched':276.1/12.69,'double':2*276.1/12.69}
PAIRS={'Ti5':('Ti+5','Ti-5',5),'Ti10':('Ti+10','Ti-10',10),'Ti20':('Ti+20','Ti-20',20),'O10':('O+10','O-10',10),'joint10':('joint+10','joint-10',10),'opp10':('opp+10','opp-10',10)}
K=np.fft.fftfreq(32)*32;K2=K[:,None]**2+K[None,:]**2;SITES=[]
def filt(tile,s):
    """exact periodic Gaussian filter of width s pm on the 32x32 unit-cell tile"""
    return tile if s==0 else np.fft.ifft2(np.fft.fft2(tile)*np.exp(-2*np.pi**2*(s/a)**2*K2)).real
def disp(tile,s):
    y,x=np.indices((160,160));res=[];t=filt(tile,s)
    for phase in range(4):
        rng=np.random.default_rng(1181600+phase);origin=79.5+rng.uniform(-.5,.5,2)
        u,v=(x-origin[0])*PIX/a,(y-origin[1])*PIX/a
        im=fourier(t,u,v);im=np.maximum(0.,im)/im.max()
        d=score(gaussian(im),refs(0,0,origin,PIX),PIX);SITES.append(int(np.isfinite(d[:,0]).sum()));res.append(np.nanmean(d,0))
    return np.array(res)
def gains(load,s,pairs=PAIRS):
    out={}
    for k,(p,m,d) in pairs.items():
        P,M=load(p),load(m);out[k]=[float(np.mean((disp(P[i],s)-disp(M[i],s))[:,0])/(2*d)) for i in range(8)]
    N=load('null');return out,[disp(N[i],s).mean(0).tolist() for i in range(8)]
st=lambda n:np.load(phys/'static'/(n+'.npz'))['planes']
th=lambda seed:(lambda n:np.load(phys/'thermal'/('%s-%d-4.npz'%(n,seed)))['planes'])
# reproduction with no filter, before anything else
g0,_=gains(st,0.);S=json.loads((phys/'static'/'gains.json').read_text())
for k in PAIRS:assert g0[k]==S['gain'][k],k
T=json.loads((phys/'thermal'/'gains-4.json').read_text());blocks={n:[] for n in SIG};nulls={n:[] for n in SIG}
for b,seed in enumerate(SEEDS):
    for n,s in SIG.items():
        g,nl=gains(th(seed),s);blocks[n].append(g);nulls[n].append(nl)
    for k in T['blocks'][b]:assert blocks['none'][b][k]==T['blocks'][b][k],(seed,k)   # the saved per-block file holds the joint pair only
C=json.loads((phys/'calibration.json').read_text())['gains']
for k in PAIRS:assert np.abs(np.mean([b[k] for b in blocks['none']],0)-np.array(C[k]['mean'])).max()<1e-12,k   # block means for every pair
print('unfiltered gains equal the saved static gains and saved joint blocks exactly; block means of every pair equal calibration.json within 1e-12')
floor=json.loads((phys/'calibration.json').read_text())['noise_floor_pm'];valid=[0,1,5]
def stat(arr):
    arr=np.array(arr);m=arr.mean(0);se=arr.std(0,ddof=1)/2;return m,m-T3*se,m+T3*se
res=dict(nm=NM,sigma_pm=SIG,valid_planes_nm=[NM[i] for i in valid],thermal={},static={},controls={})
for n in('literal','matched','double'):
    res['thermal'][n]={}
    for k in PAIRS:
        gm,gl,gh=stat([b[k] for b in blocks[n]]);dm,dl,dh=stat(np.array([b[k] for b in blocks[n]])-np.array([b[k] for b in blocks['none']]))
        verdict=['changes' if (dl[i]>0 or dh[i]<0) and abs(dm[i])>=.02 else 'no material change' if dl[i]>-.02 and dh[i]<.02 else 'inconclusive' for i in range(8)]
        res['thermal'][n][k]=dict(gain=gm.tolist(),gain_lo=gl.tolist(),gain_hi=gh.tolist(),diff=dm.tolist(),diff_lo=dl.tolist(),diff_hi=dh.tolist(),verdict=verdict)
    gs,_=gains(st,SIG[n]);res['static'][n]={k:dict(gain=gs[k],diff=(np.array(gs[k])-np.array(g0[k])).tolist()) for k in PAIRS}
    nm_=np.hypot(*np.array(nulls[n]).mean(0).T);res['controls'][n]=dict(null_pm=nm_.tolist(),null_below_floor=[bool(x<f) for x,f in zip(nm_,floor)],joint_within_0p02=[bool(abs(x)<=.02) for x in res['thermal'][n]['joint10']['diff']])
res['controls']['min_sites_of_16']=min(SITES)
res['unfiltered_thermal']={k:stat([b[k] for b in blocks['none']])[0].tolist() for k in PAIRS}
(here/'results.json').write_text(json.dumps(res,indent=1))
print('sites found, minimum of 16:',min(SITES))
for n in('literal','matched','double'):
    print('\nsigma %s = %.2f pm   (thermal, 4 configs x 4 blocks)'%(n,SIG[n]));print('  %-22s'%'nm'+''.join('%8.1f'%t for t in NM))
    for k in('Ti10','Ti5','Ti20','O10','joint10','opp10'):
        r=res['thermal'][n][k];print('  %-22s'%(k+' gain')+''.join('%8.3f'%x for x in r['gain']))
        print('  %-22s'%(k+' diff')+''.join('%+8.3f'%x for x in r['diff']))
        if k=='Ti10':
            print('  %-22s'%'   diff lo'+''.join('%+8.3f'%x for x in r['diff_lo']));print('  %-22s'%'   diff hi'+''.join('%+8.3f'%x for x in r['diff_hi']));print('  %-22s'%'   verdict'+''.join('%8s'%{'changes':'CHANGE','no material change':'same','inconclusive':'?'}[v] for v in r['verdict']))
    c=res['controls'][n];print('  %-22s'%'null pm'+''.join('%8.2f'%x for x in c['null_pm']));print('  null below floor:',c['null_below_floor'],' joint within 0.02:',c['joint_within_0p02'])
    print('  %-22s'%'static Ti10 diff'+''.join('%+8.3f'%x for x in res['static'][n]['Ti10']['diff']))
