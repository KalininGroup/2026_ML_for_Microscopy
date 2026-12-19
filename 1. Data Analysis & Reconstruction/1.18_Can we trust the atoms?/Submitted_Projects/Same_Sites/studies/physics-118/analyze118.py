"""Gain by thickness from saved planes. No abTEM needed.
Usage: python -E -B analyze118.py static <dir>   |   python -E -B analyze118.py thermal <dir> <configs>"""
import sys,json,csv
from pathlib import Path
import numpy as np
from readout import fourier,gaussian,refs,score,a,pixel
SITES=[]  # sites found out of 16 in every readout, so lost sites cannot hide in a mean
T3=3.182  # two-sided 95% t multiplier for four blocks
PIX=pixel[0];NM=[round(3.124*k,1) for k in range(1,9)]
def disp(tile,axis):
    """centre minus corners (pm, 2-vector), mean of 16 cells, for each of the four archived phases"""
    y,x=np.indices((160,160));res=[]
    for phase in range(4):
        rng=np.random.default_rng(1181600+phase+8*axis)
        origin=79.5+rng.uniform(-.5,.5,2)
        u,v=(x-origin[0])*PIX/a,(y-origin[1])*PIX/a
        im=fourier(tile,u,v);im=np.maximum(0.,im)/im.max()
        s=score(gaussian(im),refs(0,axis,origin,PIX),PIX);SITES.append(int(np.isfinite(s[:,0]).sum()))
        res.append(np.nanmean(s,0))
    return np.array(res)
PAIRS={'Ti5':('Ti+5','Ti-5',5,0),'Ti10':('Ti+10','Ti-10',10,0),'Ti20':('Ti+20','Ti-20',20,0),'O10':('O+10','O-10',10,0),
       'joint10':('joint+10','joint-10',10,0),'opp10':('opp+10','opp-10',10,0),'Tiy10':('Tiy+10','Tiy-10',10,1)}
def gains(load):
    """load(name)->planes (8,32,32). returns {pair:[gain per thickness]}, null [|d| per thickness]"""
    out={}
    for k,(p,m,d,ax) in PAIRS.items():
        try:P,M=load(p),load(m)
        except FileNotFoundError:continue
        out[k]=[float(np.mean((disp(P[i],ax)-disp(M[i],ax))[:,ax])/(2*d)) for i in range(8)]
    N=load('null');null=[disp(N[i],0).mean(0).tolist() for i in range(8)]
    return out,null
def show(title,g,null):
    print(title);print('  %-8s'%'nm'+''.join('%8.1f'%t for t in NM))
    for k,v in g.items():print('  %-8s'%k+''.join('%8.3f'%x for x in v))
    print('  %-8s'%'null pm'+''.join('%8.3f'%float(np.hypot(*n)) for n in null))
if __name__=='__main__':
    mode,d=sys.argv[1],Path(sys.argv[2])
    if mode=='static':
        g,null=gains(lambda n:np.load(d/(n+'.npz'))['planes'])
        show('STATIC gain by thickness',g,null)
        arch=Path(__file__).resolve().parents[1]/'shift-study'/'results'
        worst=0
        for p in sorted(arch.glob('scene*.npz')):
            q=np.load(p);s=tuple(int(v) for v in q['settings'])
            if s[3] or s[4]:continue
            name='null' if s[0]==0 else ('joint%+d' if s[2] else ('Tiy%+d' if s[1] else 'Ti%+d'))%s[0]
            f=d/(name+'.npz')
            if (s[2] and s[1]) or not f.exists():continue
            worst=max(worst,float(np.abs(np.load(f)['planes'][0]-q['image']).max()))
        print('V0 worst abs diff vs archived scenes at 3.1 nm: %.2e'%worst)
        if all(k in g for k in('Ti10','O10','joint10','opp10')):
            print('T1 at 3.1 nm: Ti+O-joint = %+.3f ; opp-(Ti-O) = %+.3f  (tolerance 0.05)'%(g['Ti10'][0]+g['O10'][0]-g['joint10'][0],g['opp10'][0]-(g['Ti10'][0]-g['O10'][0])))
        print('sites found per readout: min %d of 16'%min(SITES))
        (d/'gains.json').write_text(json.dumps(dict(nm=NM,gain=g,null=null,min_sites=min(SITES)),indent=1))
    else:
        k=int(sys.argv[3]);seeds=(118001,118002,118003,118004);per=[]
        for s in seeds:
            g,null=gains(lambda n,s=s:np.load(d/('%s-%d-%d.npz'%(n,s,k)))['planes']);per.append((g,null))
            show('THERMAL block %d, %d configs'%(s,k),g,null)
        print('ACROSS BLOCKS: mean and standard error')
        res={}
        for key in per[0][0]:
            arr=np.array([p[0][key] for p in per]);se=arr.std(0,ddof=1)/2;res[key]=dict(mean=arr.mean(0).tolist(),se=se.tolist(),lo=(arr.mean(0)-T3*se).tolist(),hi=(arr.mean(0)+T3*se).tolist())
            print('  %-8s mean'%key+''.join('%8.3f'%x for x in arr.mean(0)));print('  %-8s se  '%''+''.join('%8.3f'%x for x in arr.std(0,ddof=1)/2))
        nn=np.array([p[1] for p in per]);print('  null mean pm'+''.join('%8.2f'%float(np.hypot(*v)) for v in nn.mean(0)));print('  null sd pm  '+''.join('%8.2f'%float(np.hypot(*v)) for v in nn.std(0,ddof=1)))
        print('sites found per readout: min %d of 16'%min(SITES))
        (d/('gains-%d.json'%k)).write_text(json.dumps(dict(nm=NM,blocks=[p[0] for p in per],nulls=[p[1] for p in per],summary=res,min_sites=min(SITES)),indent=1))
