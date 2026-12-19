"""Direct and incremental drift-following S1/Q3 measurements. All positions are x,y."""
import numpy as np
import cv2 as cv
from motion import coords
from mechanics import mechanics,slope,footprint
from s1.model import S1
from q3.model import Recognition
from .tracking import compose,promote,scan_rows,reconcile,consistency,step_check
from .spatial import spatial, Uncertain
from .tiles import prepare, predict


def translation(ref,image,origin,search,mask,guess=(0,0)):
    """Consensus across spatially separated, normalized template matches."""
    h,w=ref.shape
    x,y=origin
    r=min(58,min(h,w)//7)
    matches=[]
    for fy in (.23,.50,.77):
        for fx in (.23,.50,.77):
            u,v=int(fx*w)-r,int(fy*h)-r
            patch=ref[v:v+2*r,u:u+2*r]
            if patch.std()<3 or mask[v:v+2*r,u:u+2*r].mean()<.8:
                continue
            left,top=x+u,y+v
            cx,cy=left+guess[0],top+guess[1]
            x0,y0=max(0,cx-search),max(0,cy-search)
            region=image[y0:max(0,cy+2*r+search),x0:max(0,cx+2*r+search)]
            if min(region.shape)<2*r:
                continue
            corr=cv.matchTemplate(region,patch,cv.TM_CCOEFF_NORMED)
            _,peak,_,(a,b)=cv.minMaxLoc(corr)
            if peak<.27:
                continue
            corr[max(0,b-5):b+6,max(0,a-5):a+6]=-1
            if peak-corr.max()<.015:
                continue
            matches.append((a+x0-left,b+y0-top,peak))
    if len(matches)<3:
        raise Uncertain('Too few distinct registration matches')
    z=np.array(matches)
    near=np.linalg.norm(z[:,None,:2]-z[None,:,:2],axis=2)<=16
    keep=near[near.sum(1).argmax()]
    if keep.sum()<max(3,len(z)*.55):
        raise Uncertain('Translation estimates disagree')
    dx,dy=np.rint(np.median(z[keep,:2],axis=0)).astype(int)
    if max(abs(dx-guess[0]),abs(dy-guess[1]))>=search:
        raise Uncertain('Drift at search limit')
    if (np.max(np.ptp(z[keep,:2],axis=0))>10 or
        (max(h,w)>1200 and keep.sum()<6)):
        raise Uncertain("Spatially varying motion")
    return (int(dx),int(dy)),float(np.median(z[keep,2])),int(keep.sum())


def register(ref,image,origin,search,mask,guess=(0,0)):
    # Distribute registration windows over the specimen. Keep the output
    # lattice and all offsets in the original full-frame coordinate system.
    h,w=ref.shape
    if mask.all():
        l,t,r,b=0,0,w,h
    else:
        x,y,mw,mh=cv.boundingRect(mask.view('u1'))
        l,t=x//10*10,y//10*10
        r,b=x+mw,y+mh
        if min(r-l,b-t)<160:
            l,t,r,b=0,0,w,h
    piece=ref[t:b,l:r]
    region=mask[t:b,l:r]
    pos=(origin[0]+l,origin[1]+t)
    try:
        return (*translation(piece,image,pos,search,region,guess),None)
    except Uncertain:
        try:
            shift,peak,count,prior=spatial(piece,image,pos,region)
        except Uncertain as failure:
            # Small crops can lack enough multiscale descriptors. Only retry
            # after both normal paths fail, with stronger translation consensus.
            wider=min(384,max(2*search,min(piece.shape)//2))
            if wider<=search:
                raise
            try:
                offset,score,n=translation(piece,image,pos,wider,region,guess)
            except Uncertain:
                raise failure from None
            if n<4 or score<.60 or max(abs(offset[k]-guess[k]) for k in (0,1))<search:
                raise failure
            return offset,score,n,None
        if (l,t,r,b)!=(0,0,w,h):
            ny,nx=prior.shape[:2]
            prior=cv.copyMakeBorder(prior,t//10,(h+9)//10-ny-t//10,
                                     l//10,(w+9)//10-nx-l//10,cv.BORDER_REPLICATE)
        return shift,peak,count,prior


def crop(image,x,y,w,h):
    inside=np.zeros((h,w),'u1')
    x0,y0=max(0,-x),max(0,-y)
    x1,y1=min(w,image.shape[1]-x),min(h,image.shape[0]-y)
    inside[y0:y1,x0:x1]=1
    if (x0,y0,x1,y1)==(0,0,w,h):
        return np.ascontiguousarray(image[y:y+h,x:x+w]),inside
    return cv.copyMakeBorder(image[y+y0:y+y1,x+x0:x+x1],y0,h-y1,x0,w-x1,cv.BORDER_REPLICATE),inside


def expand(mask,r):
    return cv.dilate(mask.astype('u1'),np.ones((2*r+1,)*2,'u1')).astype(bool)


def dark_lines(a):
    # Only a tentative baseline cue. A dark line may also be a scratch.
    dark=(cv.GaussianBlur(a,(3,3),.65)<max(12,a.mean()-2.35*a.std())).astype('u1')
    n,labels,stats,_=cv.connectedComponentsWithStats(dark)
    use=(stats[:,4]>=40)&(stats[:,2:4].max(1)>=32)
    use[0]=False
    return expand(use[labels],14)[::10,::10]


class Events:
    def __init__(self,ref):
        self.baseline=dark_lines(ref)
        self.previous=None
        self.seen=np.zeros_like(self.baseline)
        self.onset=None
        self.pending=None

    def gap(self):
        self.previous=self.pending=None

    def update(self,fields,frame,blocked):
        flag=fields['flags']
        cand=(flag&1!=0)&(flag&6==0)&fields['valid']
        n,labels,stats,_=cv.connectedComponentsWithStats(cand.astype('u1'))
        supported=stats[:,4]>=5
        supported[0]=False
        fields['candidate']=supported[labels]
        result=dict(event='NO OPENING DETECTED',candidate_sites=int(fields['candidate'].sum()),
                    onset='',event_x='',event_y='')
        if blocked:
            self.gap()
            result['event']='INDETERMINATE'
        elif supported.any():
            known=expand(self.seen,2)
            prior=expand(self.previous,2) if self.previous is not None else np.zeros_like(known)
            def hits(mask):
                return np.bincount(labels[mask],minlength=n)
            base_hits,prior_hits,known_hits=map(hits,(self.baseline,prior,known))
            priorities=np.zeros(n,int)
            for i in np.flatnonzero(supported):
                if base_hits[i]>=max(3,.25*stats[i,4]):
                    priorities[i]=1
                elif known_hits[i]>=3:
                    priorities[i]=2
                elif prior_hits[i]>=3 and self.pending and self.pending!=frame:
                    priorities[i]=4
                    self.onset=self.onset or self.pending
                else:
                    priorities[i]=3
            self.seen|=(priorities[labels]==4)|(priorities[labels]==2)
            self.previous=priorities[labels]==3
            self.pending=frame if self.previous.any() else None
            preferred=np.where(priorities==priorities.max(),stats[:,4],0).argmax()
            y,x=np.nonzero(labels==preferred)
            result.update(event_x=int(np.median(x)*10),event_y=int(np.median(y)*10))
            result['event']=['','OPENING AT BASELINE FEATURE','PERSISTENT OPENING',
                             'OPENING CANDIDATE','POSSIBLE NEW CRACK'][priorities[preferred]]
        else:
            self.gap()
            if np.any((flag&1)!=0):
                result['event']='WEAK OR OBSCURED SIGNAL'
        result['onset']=self.onset or ''
        return result


def texture_region(ref):
    """Conservative full-frame fallback for speckled samples surrounded by smooth background."""
    a=ref.astype('f')
    residual=a-cv.GaussianBlur(a,(0,0),2)
    rms=np.sqrt(cv.blur(residual**2,(31,31)).clip(min=0))
    low,high=np.percentile(rms[::4,::4],[20,80])
    if high<5 or low>.22*high:
        return None
    textured=(rms>.35*high).astype('u1')
    core=cv.morphologyEx(textured,cv.MORPH_OPEN,np.ones((35,35),'u1'))
    n,labels,stats,_=cv.connectedComponentsWithStats(core)
    if n<2:
        return None
    areas=stats[1:,cv.CC_STAT_AREA]
    main=areas.argmax()
    # Ambiguous multiple specimens need an explicit user mask.
    if areas[main]<.75*areas.sum() or areas[main]<.1*a.size:
        return None
    region=(labels==main+1).astype('u1')
    region=cv.morphologyEx(region,cv.MORPH_CLOSE,np.ones((31,31),'u1'))
    region=cv.erode(region,np.ones((33,33),'u1')).astype(bool)
    support=cv.erode(region.view('u1'),np.ones((53,53),'u1'))[::10,::10]
    return region if support.sum()>=25 else None


class Monitor:
    def __init__(self,reference,roi=None,mask=None,search=96,pixel_um=None,plane_strain=False,feature=None,incremental=False,scan='off',check_every=5,strain_radius=2,strain_shape='square',auto_texture=True):
        self.shape=reference.shape
        self.dtype=reference.dtype
        self.roi=roi or (0,0,reference.shape[1],reference.shape[0])
        x,y,w,h=self.roi
        if min(x,y)<0 or min(w,h)<160 or x+w>reference.shape[1] or y+h>reference.shape[0]:
            raise ValueError('Choose an in-frame region at least 160 pixels per side')
        if 20*strain_radius+53>min(w,h):
            raise ValueError('Strain fitting window too large for this ROI')
        self.window=footprint(strain_radius,strain_shape)
        self.radius,self.geometry=strain_radius,strain_shape
        if mask is not None and mask.shape!=self.shape:
            raise ValueError('Mask and reference dimensions differ')
        self.mask=np.ones((h,w),bool) if mask is None else mask[y:y+h,x:x+w]>0
        if not self.mask.any():
            raise ValueError('Empty reference mask')
        sample=reference[y:y+h,x:x+w][self.mask]
        self.levels=(0.,255.) if reference.dtype==np.uint8 else tuple(np.percentile(sample,[.05,99.95]))
        if self.levels[1]<=self.levels[0]:
            raise ValueError('Reference has no contrast')
        self.ref=self.scale(reference[y:y+h,x:x+w])
        if self.ref[self.mask].std()<3:
            raise ValueError('Low reference contrast')
        self.estimator=S1()
        self.incremental=incremental
        self.scan=scan
        self.check_every=check_every
        self.steps=0
        self.anchor=None
        self.ref,self.ref_rows,self.ref_rms,self.ref_scan=scan_rows(self.ref,scan)
        if self.ref_scan=='suspect':
            raise ValueError('Reference shows strong row jitter. Select a stable reference.')
        self.auto_mask=False
        if auto_texture and incremental and mask is None and (h,w)==self.shape:
            region=texture_region(self.ref)
            if region is not None:
                self.mask=region
                self.auto_mask=True
        self.track=prepare(self.estimator,self.ref)
        self.quality=Recognition()
        from .visual import Visual
        self.visual=Visual()
        self.events=Events(self.ref)
        self.guess=(0,0)
        self.search=search
        self.pixel_um=pixel_um
        self.plane=plane_strain
        self.xy=coords((h,w),10)
        self.feature=feature
        if feature is not None:
            fx,fy,r=self.feature
            if not (x<=fx<x+w and y<=fy<y+h and r>=20):
                raise ValueError('Feature center must be in the ROI, radius at least 20 px')
        self.support=cv.erode(self.mask.astype('u1'),np.ones((53,53),'u1'))[::10,::10].astype(bool)
        self.support &= (self.xy[...,0]>=26)&(self.xy[...,1]>=26)&(self.xy[...,0]<w-26)&(self.xy[...,1]<h-26)
        if self.support.sum()<25:
            raise ValueError('Too little supported texture in mask')

    def scale(self,a):
        if a.dtype==np.uint8:
            return np.ascontiguousarray(a)
        lo,hi=self.levels
        return np.rint((a.astype('f')-lo)*(255/(hi-lo))).clip(0,255).astype('u1')

    def analyze(self,current,key):
        if current.shape!=self.shape or current.dtype!=self.dtype:
            raise Uncertain('Frame size or bit depth changed')
        image=self.scale(current)
        x,y,w,h=self.roi
        anchor=self.anchor
        self.steps+=1
        check=''
        used='direct'
        refid='origin'
        depth=1
        if anchor is not None:
            try:
                shift,peak,count,prior=register(anchor.image,image,(x,y),self.search,anchor.mask,anchor.shift)
            except Uncertain:
                anchor=None
        if anchor is None:
            shift,peak,count,prior=register(self.ref,image,(x,y),self.search,self.mask,self.guess)
        dx,dy=shift
        cur,inside=crop(image,x+dx,y+dy,w,h)
        cur,row_shift,row_rms,scan_state=scan_rows(cur,self.scan)
        def direct():
            seed=prior
            if anchor is not None:
                # The incremental seed lives on the anchor, not the original grid.
                # Independently initialize the audit on the original reference.
                try:
                    off,_,_,grid=register(self.ref,image,(x,y),self.search,self.mask,shift)
                    seed=np.zeros_like(self.xy) if grid is None else grid
                    seed=seed+np.float32(off)-np.float32(shift)
                except Uncertain:
                    seed=None
            return predict(self,self.ref,cur,self.track,shift,seed)
        if anchor is None:
            q,s=direct()
        else:
            local_q,local_s=predict(self,anchor.image,cur,anchor.tracker,(0,0),prior)
            q,s=compose(anchor,local_q,local_s,self.xy,shift,self.quality.thresholds)
            used='composed'
            refid=anchor.key
            depth=anchor.depth+1
            if self.steps%self.check_every==0 or q['valid'].sum()<.68*self.support.sum():
                d,ds=direct()
                shared=q['valid']&d['valid']&self.support
                if shared.any():
                    check=float(np.median(np.linalg.norm((q['uv']-d['uv'])[shared],axis=1)))
                    if (check<.12 and np.nanmean(ds['vector_confidence'][shared])>.65
                        and not np.any(s['flags'][shared]&1)):
                        q,s=d,ds
                        used,refid,depth='reanchored','origin',1
        center=anchor.shift if anchor is not None else self.guess
        widened=max(abs(shift[k]-center[k]) for k in (0,1))>=self.search
        method='spatial' if prior is not None else ('expanded' if widened else 'translation')
        audit=dict(registration=method)
        if prior is not None:
            audit.update(seed_px=prior+np.float32(shift),seed_reference=anchor.key if anchor else "origin")
        if depth>1:
            raw=q['uv']
            correction,corr=reconcile(self.ref,cur,shift,raw,q['valid']&self.support,s['flags'])
            q['uv']=raw+correction
            audit.update(before_alignment=raw,reference_corr=corr)
            # Each absolute reference check limits the weakest-link score once.
            # Multiplication would count overlapping reference evidence repeatedly.
            penalty=np.where(np.isfinite(corr),((corr-.45)/.45).clip(0,1),.7)
            for name in ('vector_confidence','strain_confidence'):
                np.minimum(s[name],penalty,out=s[name])
        end=self.xy+q['uv']+np.float32([x,y])
        local=end-np.float32([x+dx,y+dy])
        valid=q['valid']&self.support
        for p,(width,height) in [(end,self.shape[::-1]),(local,(w,h))]:
            valid&=(p[...,0]>=26)&(p[...,1]>=26)&(p[...,0]<width-26)&(p[...,1]<height-26)
        if valid.sum()<25:
            raise Uncertain('Insufficient overlap with reference')
        uv=np.where(valid[...,None],q['uv'],np.nan)
        if depth==1:
            s['step_confidence']=s['vector_confidence'].copy()
        s['step_confidence'][~valid]=np.nan
        kin=mechanics(*slope(np.nan_to_num(uv),valid,10,self.radius,self.geometry),plane_strain=self.plane)
        gauges=kin['strain_valid']
        for k in ('jump','blur','loss','vector_confidence','strain_confidence'):
            s[k][~(gauges if k=='strain_confidence' else valid)]=np.nan
        flags=s['flags']
        flags[~valid]=8
        flags&=np.uint8(239)
        flags[~gauges]|=16
        warning=cv.dilate(((flags&7)!=0).astype('u1'),self.window).astype(bool)
        reliable=gauges&~warning&(s['strain_confidence']>=.8)
        usable=valid&(flags&7==0)&(s['vector_confidence']>=.5)
        vectors=uv[usable if usable.sum()>24 else valid]
        lo,hi=np.percentile(vectors,[10,90],axis=0)
        drift=np.clip(vectors,lo,hi).mean(0).astype('f')
        f=dict(**s,**kin,uv=uv,valid=valid,uv_relative=uv-drift,translation_px=drift,
               warning_gauge=warning&gauges,reliable=reliable,origin_px=np.int32([x,y]),
               pitch_px=10,strain_radius=self.radius,strain_shape=self.geometry,gauge_span_px=20*self.radius,offset_px=np.int32(shift),pixel_um=self.pixel_um or np.nan)
        if self.pixel_um:
            f.update(uv_um=uv*self.pixel_um,uv_relative_um=f['uv_relative']*self.pixel_um)
        blur,loss=[float(((flags[valid]&b)!=0).mean()) for b in (4,2)]
        conf=float(s['vector_confidence'][valid].mean())
        inconsistent=consistency(self.ref,cur,uv,valid,shift,affine=depth>1)
        step_conf=float(s['step_confidence'][valid].mean())
        step_bad=step_check(anchor,self.xy,valid,cur,local_q) if depth>1 else inconsistent
        retained=float(valid.sum()/self.support.sum())
        blocked=step_bad>.25 or scan_state=='suspect' or blur>.45 or loss>.35 or step_conf<.22 or retained<.5
        total_ok=not blocked and inconsistent<=.25 and conf>=.22
        f.update(total_ok=total_ok,step_inconsistent=step_bad,reference_inconsistent=inconsistent)
        f.update(**audit,row_shift_px=row_shift,scan_state=scan_state,tracking=used,anchor=refid,depth=depth)
        info=dict(step_conf=step_conf,step_inconsistent=step_bad,retained=retained,total_ok=total_ok,registration=method,inconsistent=inconsistent,tracking=used,anchor=refid,depth=depth,direct_delta=check,scan=scan_state,row_rms=row_rms,
                  promoted=False,dx=dx,dy=dy,common_x=float(drift[0]),common_y=float(drift[1]),matches=count,correlation=peak,
                  vector_conf=conf,strain_conf=float(s['strain_confidence'][gauges].mean()) if gauges.any() else '',
                  blur=blur,loss=loss,usable=float(reliable.sum()/max(gauges.sum(),1)),
                  state='CHECK SCAN' if scan_state=='suspect' else 'CHECK FOCUS' if blur>.45 else 'CHECK MATCH' if step_bad>.25 else 'LOW QUALITY' if blocked else 'TRACKING',
                  shear_p95='',hot_x='',hot_y='',hot_shear='')
        if not total_ok:
            reliable[:]=False
            info['usable']=0.
        if reliable.sum()>=9:
            shear=kin['max_shear']
            smooth=cv.boxFilter(np.where(reliable,shear,0.),-1,(3,3),normalize=False)
            num=cv.boxFilter(reliable.astype('f'),-1,(3,3),normalize=False)
            good=reliable&(num>=6)
            info['shear_p95']=float(np.percentile(shear[reliable],95))
            if good.any():
                avg=np.where(good,smooth/np.maximum(num,1),-1)
                i,j=np.unravel_index(avg.argmax(),avg.shape)
                info.update(hot_x=x+10*j,hot_y=y+10*i,hot_shear=float(avg[i,j]))
        if self.feature is not None:
            f['feature_xyr']=np.int32(self.feature)
            from .inspect_feature import statistics
            info.update(statistics(f,self.feature))
        event=self.events.update(f,key,blocked)
        info.update(self.visual.measure(cur,inside,local,f,blocked))
        if event['event_x']!='':
            event['event_x']+=x
            event['event_y']+=y
        if not blocked:
            self.guess=shift
            if used=='direct':
                self.anchor=None
            if (self.incremental and step_conf>=.38 and blur<.08 and loss<.04
                and not f['candidate'].any()):
                new=promote(self,cur,inside,key,f,depth)
                if new is not None:
                    self.anchor=new
                    info['promoted']=True
        f['aligned_support']=inside.astype(bool)
        return info|event,f,np.where(inside,cur,0)
