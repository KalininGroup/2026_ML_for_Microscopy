"""Task 3: request -> candidate features -> ranking -> follow-up measurement plan.
Rule-based request parser (no LLM needed); each sample has a feature extractor."""
import json, re, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})

# ---------------- request parser ----------------
VOCAB={'cu-rich':'phase0','copper-rich':'phase0','cu matrix':'phase0','zn-rich':'phase1','zinc-rich':'phase1',
       'nb-rich':'phase1','filament':'phase1','soft':'phase1','ldpe':'phase1','stiff':'phase0','matrix':'phase0',
       'relief':'relief','rough':'relief','roughness':'relief','topograph':'relief','height step':'step','step height':'step','step':'step',
       'boundar':'boundary','interface':'boundary','inclusion':'inclusion','particle':'inclusion','pit':'inclusion',
       'larger than':'minsize','adhesion':'mech','stiffness':'mech','modulus':'mech'}
def parse(req):
    r=req.lower(); q={'want':set(),'min_size_um':0.0}
    for k,v in VOCAB.items():
        if k in r: q['want'].add(v)
    m=re.search(r'larger than\s*([\d.]+)\s*(µm|um|micron)',r)
    if m: q['min_size_um']=float(m.group(1))
    q['measure']='AFM roughness' if 'roughness' in r else ('AFM step height' if 'step' in r else ('FIRE adhesion/stiffness' if 'mech' in q['want'] else 'AFM'))
    q['want']=sorted(q['want']); return q

def tiles(shape,n):
    H,W=shape
    for y in range(0,H-n+1,n):
        for x in range(0,W-n+1,n): yield y,x

# ---------------- brass ----------------
def brass(req):
    q=parse(req); Z=np.load('brass_maps.npz'); PX=0.02787; n=int(round(1.5/PX))
    phase=Z['phase']; va=Z['va']; cls=Z['cls']; hA=Z['h_afm_bp']; hB=Z['h_bsd_bp']
    edge=np.isin(cls,[3,4]); incl=cls==5
    want_phase=0 if 'phase0' in q['want'] else (1 if 'phase1' in q['want'] else None)
    C=[]
    for y,x in tiles(phase.shape,n):
        sl=(slice(y,y+n),slice(x,x+n))
        fa=va[sl].mean(); ph=(phase[sl]==want_phase).mean() if want_phase is not None else 1.0
        if fa>0.8: rough=np.std(hA[sl][va[sl]])*1000; src='AFM (measured)'; conf=1.0
        else: rough=np.std(hB[sl])*1000; src='BSD estimate'; conf=0.5   # BSD sees slopes along one axis only -> underestimates
        e=edge[sl].mean(); conf*=ph*(1-e)
        C.append(dict(y=y,x=x,size=n,phase_frac=ph,rough_nm=rough,source=src,edge=e,incl=incl[sl].mean(),conf=conf))
    r=np.array([c['rough_nm'] for c in C]); rz=(r-np.median(r))/(1.4826*np.median(np.abs(r-np.median(r))))
    for c,z in zip(C,rz):
        c['relief_z']=z; c['score']=c['phase_frac']*max(z,0)*(0.5+0.5*c['conf'])
    cand=sorted([c for c in C if c['phase_frac']>0.6 and c['relief_z']>2],key=lambda c:-c['score']); C=[]
    for c in cand:
        if all(abs(c['y']-d['y'])>2*n or abs(c['x']-d['x'])>2*n for d in C) and not (c['incl']>0.05 and any(d['incl']>0.05 for d in C)): C.append(c)
        if len(C)==5: break
    for c in C:
        if c['source']=='BSD estimate':
            c['action']=f"AFM roughness scan {1.5:.1f}x{1.5:.1f} um here (not yet measured; BSD estimate {c['rough_nm']:.0f} nm, likely low)"
        elif c['incl']>0.05:
            c['action']="Already in AFM field; inclusion present -> EDS point spectrum on inclusion to identify it"
        else:
            c['action']=f"Already measured by AFM: Rq {c['rough_nm']:.0f} nm; only high-res AFM if finer detail needed"
        if c['edge']>0.2: c['action']+="; near phase boundary -> confirm phase with high-res EDS"
    return q,C,Z['se'],PX,va

# ---------------- wire ----------------
def wire(req):
    q=parse(req); Z=np.load('wire_maps.npz'); PX=0.06; n=int(round(5/PX))
    phase=Z['phase']; va=Z['va']; afm=Z['afm']
    C=[]
    for y,x in tiles(phase.shape,n):
        sl=(slice(y,y+n),slice(x,x+n)); f1=(phase[sl]==1).mean(); mix=min(f1,1-f1)*2   # both phases present -> step measurable
        fa=va[sl].mean()
        if fa>0.8:
            a=afm[sl]; p=phase[sl]
            step=(np.nanmedian(a[p==1])-np.nanmedian(a[p==0]))*1000 if (p==1).any() and (p==0).any() else np.nan
            src='AFM (measured)'
        else: step=np.nan; src='no topography data'
        C.append(dict(y=y,x=x,size=n,mix=mix,step_nm=step,afm_frac=fa,source=src))
    meas=[c for c in C if c['source']!='no topography data']; todo=[c for c in C if c['afm_frac']<0.2]
    ref=np.nanmedian([c['step_nm'] for c in meas])
    for c in todo: c['score']=c['mix']; c['action']=f"AFM step-height scan 5x5 um (both phases present: {c['mix']*100:.0f}% mix); expect ~{ref:.0f} nm from measured field"
    for c in meas: c['score']=-1; c['action']=f"Measured: filament step {c['step_nm']:.0f} nm"
    best=sorted(todo,key=lambda c:-c['score'])[:5]
    return q,best,Z['se'],PX,va,meas

# ---------------- polymer ----------------
def polymer(req):
    q=parse(req); Z=np.load('poly_maps.npz'); PX=0.04
    S=Z['S']; va=Z['va']; cls=Z['cls']
    Sz=(S-np.median(S))/(1.4826*np.median(np.abs(S-np.median(S))))
    se7=Z['se7']; SEz=ndi.gaussian_filter((se7-np.median(se7))/(1.4826*np.median(np.abs(se7-np.median(se7)))),1.0)
    dark=ndi.binary_opening(ndi.gaussian_filter(Sz,1.5)<-2.0,iterations=2)
    lab,nl=ndi.label(dark); objs=ndi.find_objects(lab)
    soft=cls==1
    C=[]; tp=fp=0
    for i,o in enumerate(objs):
        m=lab[o]==i+1; area=m.sum()*PX**2; d=2*np.sqrt(area/np.pi)
        yy,xx=np.nonzero(m); 
        if len(yy)<20: continue
        ev=np.linalg.eigvalsh(np.cov(np.stack([yy,xx]))); aspect=np.sqrt(ev[1]/max(ev[0],1e-6))
        if aspect>1.6: continue
        # relief shadows come with a bright partner (edge/particle); true domains are dark discs only
        bb=tuple(slice(max(sl_.start-8,0),sl_.stop+8) for sl_ in o)
        if ndi.gaussian_filter(Sz,1.0)[bb].max()>3.0 or np.abs(SEz[bb]).max()>4.5: continue
        cy,cx=ndi.center_of_mass(lab==i+1)
        inside=va[o][m].mean()>0.9
        if inside:
            is_soft=soft[o][m].mean()>0.3; tp+=is_soft; fp+=(not is_soft)
        C.append(dict(cy=cy,cx=cx,d_um=d,inside=inside,contrast=float(-Sz[o][m].mean())))
    prec=tp/max(tp+fp,1)
    for c in C:
        c['score']=(c['d_um']>=q['min_size_um'])*c['d_um']*(1.0 if not c['inside'] else 0.2)
        c['action']=(f"FIRE adhesion/stiffness map 2x2 um (predicted soft domain, d={c['d_um']:.1f} um, BSD-based precision {prec*100:.0f}%)" if not c['inside']
                     else f"Already in FIRE field (d={c['d_um']:.1f} um)")
    best=sorted([c for c in C if c['d_um']>=q['min_size_um']],key=lambda c:-c['score'])[:5]
    return q,best,Z['S'],PX,va,dict(n_candidates=len(C),bsd_precision_in_fire_field=prec)

def draw(name,req,q,C,img,PX,va,fn,box=True):
    fig,ax=plt.subplots(1,2,figsize=(22,10.5),gridspec_kw=dict(width_ratios=[1,0.95]))
    lo,hi=np.percentile(img,[1,99]); ax[0].imshow(img,cmap='gray',vmin=lo,vmax=hi); ax[0].axis('off')
    ax[0].contour(va.astype(float),levels=[0.5],colors=['#00bfff'],linewidths=2.5)
    for i,c in enumerate(C):
        if box: ax[0].add_patch(Rectangle((c['x'],c['y']),c['size'],c['size'],fill=False,ec='yellow',lw=3)); tx,ty=c['x']+c['size']/2,c['y']+c['size']/2
        else: r=max(c['d_um']/PX/2+8,15); ax[0].add_patch(Circle((c['cx'],c['cy']),r,fill=False,ec='yellow',lw=3)); tx,ty=c['cx']+r+15,c['cy']
        ax[0].text(tx,ty,str(i+1),color='yellow',fontsize=28,fontweight='bold',ha='center',va='center')
    ax[0].set_title(f'{name}: ranked candidates (blue = AFM/FIRE field)'+(' on BSD' if name.startswith('PS') else ' on SE')+'',fontsize=21)
    ax[1].axis('off')
    import textwrap
    lab={'Brass':{'phase0':'Cu-rich','phase1':'Zn-rich'},'Nb3Sn wire':{'phase0':'Cu matrix','phase1':'Nb filament'},'PS/LDPE polymer':{'phase0':'stiff matrix','phase1':'soft domain'}}[name]
    nice=[lab.get(w,{'relief':'surface relief','step':'step height','mech':'mechanical map','minsize':f'size > {q["min_size_um"]:g} um','boundary':'boundary','inclusion':'inclusion'}.get(w,w)) for w in q['want']]
    txt='Request:\n"'+'\n '.join(textwrap.wrap(req,48))+'"\n\nParsed: '+' + '.join(nice)+'\n\nPlan:'
    for i,c in enumerate(C): txt+=f"\n{i+1}. "+"\n    ".join(textwrap.wrap(c['action'],46))
    ax[1].text(0,1,txt,va='top',ha='left',fontsize=18,family=['Arial','Liberation Sans'])
    plt.tight_layout(); plt.savefig(fn,dpi=80)

if __name__=='__main__':
    out={}
    R1='Find Cu-rich regions with notable surface relief and recommend where to measure roughness'
    q,C,img,PX,va=brass(R1); draw('Brass',R1,q,C,img,PX,va,'task3_brass.png'); out['brass']=dict(request=R1,parsed=q,plan=C)
    R2='Find Cu matrix next to Nb-rich filaments and recommend where to measure step height'
    q,C,img,PX,va,meas=wire(R2); draw('Nb3Sn wire',R2,q,C,img,PX,va,'task3_wire.png')
    out['wire']=dict(request=R2,parsed=q,plan=C,measured_steps_nm=[round(m['step_nm'],1) for m in meas if np.isfinite(m['step_nm'])])
    R3='Find soft domains larger than 1 um and recommend where to measure adhesion'
    q,C,img,PX,va,info=polymer(R3); draw('PS/LDPE polymer',R3,q,C,img,PX,va,'task3_polymer.png',box=False); out['polymer']=dict(request=R3,parsed=q,plan=C,**info)
    json.dump(out,open('task3_plans.json','w'),indent=1,default=lambda o: float(o) if isinstance(o,(np.floating,np.integer)) else str(o))
    for k,v in out.items():
        print('==',k,v['parsed']); [print('  ',i+1,c['action']) for i,c in enumerate(v['plan'])]
    print('polymer info',info,' wire measured steps',out['wire']['measured_steps_nm'])
