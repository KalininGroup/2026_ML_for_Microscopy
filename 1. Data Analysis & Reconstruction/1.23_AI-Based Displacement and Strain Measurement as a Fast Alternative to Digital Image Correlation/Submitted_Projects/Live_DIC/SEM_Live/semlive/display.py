"""Shared reference-coordinate display and offline snapshot renderer."""
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import cv2 as cv

LAYERS=('Max shear (raw)','Exx','Eyy','Exy','Opening','Blur','Pattern loss','Strain confidence',
        'Vector confidence','Relative u','Relative v','Total u','Total v','Principal 1','Principal 2','Reference','Max shear (screened)','Step confidence','Image crack score','Both detectors',
        'DIC shear (checked)','DIC shear (raw)','DIC Exx (raw)','DIC Eyy (raw)','DIC Exy (raw)',
        'DIC u (raw)','DIC v (raw)','DIC correlation','DIC coarse stability','S1 shear (rechecked)','S1 confidence (new)','DIC periodic check','Band preview')
INK='#163147'
MUTED='#466370'
GREEN='#007265'
PINK='#c71d59'


@lru_cache(maxsize=24)
def font(size,bold=False):
    for name in ['C:/Windows/Fonts/segoeui'+('b' if bold else '')+'.ttf','DejaVuSans.ttf']:
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def layer(fields,mode):
    if mode==32:
        if not all(k in fields for k in ('uv','valid','flags','total_ok','scan_state')):
            return np.full_like(fields['max_shear'],np.nan)
        from .localize import adaptive
        return adaptive(fields)[0]
    if mode>=20:
        missing=np.full_like(fields['max_shear'],np.nan)
        if 'dic_shear' not in fields:
            return missing
        if mode==31:
            return fields.get('period_residual_shear',missing)
        if mode==29:
            return np.where(fields.get('s1_checked',False),fields['max_shear'],np.nan)
        if mode==30:
            return fields.get('checked_confidence',missing)
        if mode==20:
            return np.where(fields['dic_checked'],fields['dic_shear'],np.nan)
        if mode==21:
            return fields['dic_shear']
        if mode<=24:
            return fields['dic_strain'][...,mode-22]
        if mode<=26:
            return fields['dic_uv'][...,mode-25]
        if mode==27:
            return fields['dic_score']
        return np.where(fields.get('dic_stable',False),fields['dic_shear'],np.nan)
    if mode in (18,19):
        key='visual_score' if mode==18 else 'visual_both'
        if key not in fields:
            return np.full_like(fields['max_shear'],np.nan)
        return fields[key] if mode==18 else np.where(fields['valid'],fields[key].astype('f'),np.nan)
    if mode==17:
        return fields['step_confidence'] if 'step_confidence' in fields else np.full_like(fields['max_shear'],np.nan)
    if mode==16:
        return np.where(fields["reliable"],fields["max_shear"],np.nan)
    if mode==0:
        return fields['max_shear']
    if mode<=3:
        return fields['strain'][...,mode-1]
    if mode<=8:
        return fields[['jump','blur','loss','strain_confidence','vector_confidence'][mode-4]]
    if mode<=12:
        return fields['uv_relative' if mode<11 else 'uv'][...,(mode-9)%2]
    if mode<=14:
        return fields['principal'][...,mode-13]
    return None


def palette(mode):
    if mode in (4,5,6,18,19):
        return np.float32([[19,34,60],[66,53,128],[190,53,104],[252,118,45],[255,245,152]])
    if mode in (7,8,17,27,30):
        return np.float32([[153,38,53],[228,110,52],[254,221,158],[105,185,158],[0,105,95]])
    if mode in (0,16,20,21,28,29,31,32):
        return np.float32([[31,24,90],[57,66,157],[25,137,156],[86,197,101],[255,233,62]])
    return np.float32([[19,60,130],[79,154,195],[245,245,230],[231,124,80],[162,16,51]])


def color(t,mode):
    c=palette(mode)
    return np.stack([np.interp(t,np.linspace(0,1,len(c)),v) for v in c.T],-1).astype('u1')


def limits(mode,strain,disp):
    if mode==27:
        return -1,1
    if 4<=mode<=8 or mode in (17,18,19,30):
        return 0,1
    if mode in (0,16,20,21,28,29,31,32):
        return 0,strain
    v=disp if (9<=mode<=12 or mode in (25,26)) else strain
    return -v,v


FEATURES=((1,'Opening','#ff1572'),(4,'Blur','#13dfff'),(2,'Pattern loss','#ff9618'),
          (8,'Low strain confidence','#b897ff'),(16,'Image crack','#27e891'))


def selected(warnings,mode):
    # Old snapshot callers pass a Boolean. Desktop controls pass a bit mask.
    if isinstance(warnings,bool):
        return 7 if warnings and mode not in (4,5,6,7,8,15) else 0
    return int(warnings)


def overlay(ref,fields,mode,limit,disp,warnings=True,opacity=.66,feature_opacity=.85,bounds=None,size=None):
    """Composite in reference coordinates. Optional preview avoids full-size RGB copies."""
    h,w=ref.shape
    width,height=size or (w,h)
    gray=ref if size is None else cv.resize(ref,size,interpolation=cv.INTER_AREA)
    rgb=cv.cvtColor(gray,cv.COLOR_GRAY2RGB)
    if fields is None:
        return rgb
    flag=fields['flags']
    z=layer(fields,mode)
    if z is not None:
        lo,hi=bounds or limits(mode,limit,disp)
        cells=color(np.nan_to_num((z-lo)/(hi-lo)).clip(0,1),mode)
        valid=np.isfinite(z)
    bits=selected(warnings,mode)
    if not bits and (z is None or opacity==0):
        return rgb
    # Draw fill plus edges. Interleaved bands retain both colours where flags overlap.
    def index(n,native,steps):
        return np.minimum((((np.arange(n)+.5)*native/n+4.5)/10).astype(int),steps-1)
    iy=index(height,h,len(flag))
    ix=index(width,w,flag.shape[1])
    active=[]
    for bit,_,tint in FEATURES:
        if not bits&bit:
            continue
        if bit==16:
            if 'visual_sites' not in fields:
                continue
            mask=fields['visual_sites']
        elif bit==8:
            mask=fields['strain_valid']&(fields['strain_confidence']<.8)
        else:
            mask=(flag&bit!=0)&(flag&8==0)
        if not mask.any():
            continue
        # Keep isolated warnings visible even when the preview is smaller
        # than the 10 px lattice. The native PNG uses exact cell extents.
        if height<mask.shape[0] or width<mask.shape[1]:
            yy,xx=np.nonzero(mask)
            py=((10*yy+.5)*height/h).astype(int).clip(0,height-1)
            px=((10*xx+.5)*width/w).astype(int).clip(0,width-1)
            mask=mask.copy()
            mask[iy[py],ix[px]]=True
        active.append((mask,np.frombuffer(bytes.fromhex(tint[1:]),dtype='u1')))
    for start in range(0,height,384):
        # A one-row halo keeps contours continuous across rendering chunks.
        lo=max(0,start-1)
        hi=min(height,start+385)
        tile=np.ix_(iy[lo:hi],ix)
        base=rgb[lo:hi].copy()
        if z is not None and opacity:
            mixed=cv.addWeighted(base,1-opacity,cells[tile],opacity,0)
            np.copyto(base,mixed,where=valid[tile][...,None])
        if active and feature_opacity:
            masks=[mask[tile] for mask,_ in active]
            count=np.sum(masks,axis=0,dtype='u1')
            rank=((np.arange(lo,hi)[:,None]+np.arange(width))//3)%np.maximum(1,count)
            for mask,(_,tint) in zip(masks,active):
                here=mask&(rank==0)
                rank-=mask
                if not here.any():
                    continue
                inner=cv.erode(mask.view('u1'),np.ones((3,3),'u1'))
                alpha=(feature_opacity*(1-.55*inner[here])).astype('f')[:,None]
                base[here]=np.rint((1-alpha)*base[here]+alpha*tint)
        rgb[start:start+384]=base[start-lo:start-lo+384]
    return rgb


def auto_limits(fields,mode,strain,disp):
    default=limits(mode,strain,disp)
    if fields is None or mode in (15,18,19,27,30):
        return default
    z=layer(fields,mode)
    values=z[np.isfinite(z)]
    if not values.size:
        return default
    lo,hi=float(values.min()),float(values.max())
    if mode in (0,16,20,21,28,29,31,32):
        return (0.,hi) if hi>0 else default
    if mode in (4,5,6,7,8,17):
        return (lo,hi) if hi>lo else default
    # Keep neutral colours at zero for signed displacement and strain.
    bound=max(abs(lo),abs(hi))
    return (-bound,bound) if bound else default


def graph_range(rows,keys,fixed,auto):
    if not auto:
        return fixed
    values=[float(row[k]) for row in rows[-100:] for k in keys
            if row.get(k) not in ('',None) and np.isfinite(row[k])]
    if not values:
        return fixed
    if 'feature_raw' in keys:
        peak=max(values)
        return (0.,1.05*peak) if peak>0 else fixed
    pad=max(.025,.05*(max(values)-min(values)))
    return max(0.,min(values)-pad),min(1.,max(values)+pad)


def fmt(v,k=3):
    return f'{v:.{k}f}' if v not in (None,'') and np.isfinite(v) else '—'


def load_plots(d,rows,current,base,frozen=None):
    for left,key,title in [(22,'crosshead_mm','Travel (mm)'),(642,'timestamp_s','Time (s)')]:
        points=[]
        for row in rows:
            x,y=row.get(key),row.get('force_N')
            points.append((x,y) if x not in ('',None) and y not in ('',None) and np.isfinite(x) and np.isfinite(y) else None)
        valid=[p for p in points if p is not None]
        d.rectangle((left,base,left+594,base+161),fill='white')
        def text(x,y,t,anchor='lt',bold=False):
            d.text((left+x,base+y),t,font=font(16 if bold else 14,bold),fill=INK if bold else MUTED,anchor=anchor)
        text(12,9,'Force (N)   /   '+title,bold=True)
        if not valid:
            text(14,70,'No paired measurements')
            continue
        def extent(vals):
            lo,hi=min(0,min(vals)),max(0,max(vals))
            return (lo,hi) if lo<hi else (0.,1.)
        limits=tuple(extent(a) for a in zip(*valid))
        if frozen is not None:
            limits=frozen.setdefault(key,limits)
        (x0,x1),(y0,y1)=limits
        for frac in [0,.5,1]:
            x=left+79+round(463*frac)
            y=base+128-round(87*frac)
            d.line((left+79,y,left+542,y),fill='#d4dfe2')
            text(72,y-base,f'{y0+frac*(y1-y0):.4g}','rm')
            text(x-left,135,f'{x0+frac*(x1-x0):.4g}','mt')
        prev=mark=None
        clipped=False
        for row,p in zip(rows,points):
            if p is None:
                prev=None
                continue
            x,y=p
            if not (x0<=x<=x1 and y0<=y<=y1):
                clipped=True
                prev=None
                continue
            px=left+79+round(463*(x-x0)/(x1-x0))
            py=base+128-round(87*(y-y0)/(y1-y0))
            if prev:
                d.line((prev,(px,py)),fill=GREEN,width=3)
            d.ellipse((px-2,py-2,px+2,py+2),fill=GREEN)
            prev=(px,py)
            if row.get('file')==current.get('file'):
                mark=prev
        if mark:
            x,y=mark
            d.ellipse((x-6,y-6,x+6,y+6),fill=PINK,outline='white',width=2)
            text(565,10,'Current frame','rt')
            d.ellipse((left+573,base+12,left+582,base+21),fill=PINK)
        if clipped:
            text(275,10,'Outside fixed axes')


def panel(info,f,ref,cur,history,mode=0,limit=.04,disp=8,warnings=True,opacity=.66,feature_opacity=.85,bounds=None,
          auto_graphs=True,show_feature=None,loads=None,frozen=None,selection=None,origin=(0,0)):
    if show_feature is None:
        show_feature=f is not None and 'feature_xyr' in f
    loads=history if loads is None else loads
    charts=any(r.get('force_N') not in ('',None) for r in loads)
    height=924 if show_feature else 803
    im=Image.new('RGB',(1260,height+(175 if charts else 0)),'#eef3f4')
    if charts:
        load_plots(ImageDraw.Draw(im),loads,info,height,None if auto_graphs else frozen)
    if selection is None and f is not None and 'feature_xyr' in f:
        selection=f['feature_xyr']
    if f is not None:
        origin=f['origin_px']
    d=ImageDraw.Draw(im)
    def label(x,y,t,k=16,col=INK,b=False):
        d.text((x,y),str(t),font=font(k,b),fill=col,anchor='lt')
    d.rectangle((0,0,1260,72),fill=INK)
    mode_name='S1 + Q3'
    if f is not None:
        mode_name+='    /    HYBRID DIC' if 'dic_shear' in f else '    /    CNN ONLY'
    label(22,12,'SEM LIVE    /    '+mode_name,15,'#81dfd0',True)
    label(22,37,info.get('file','Waiting for a stable image')[:55],20,'white',True)
    state=info.get('state','WAITING')
    event=info.get('event','')
    mode_text='  /  '+info.get('tracking','').upper()+'  '+str(info.get('depth','')) if 'tracking' in info else ''
    if info.get('registration')=='spatial':
        mode_text+='  /  SPATIAL'
    elif info.get('registration')=='expanded':
        mode_text+='  /  EXPANDED'
    if info.get('scan')=='corrected':
        mode_text+='  /  ROW CORRECTION'
    label(641,13,state+mode_text,17,'#90e4d6' if state in ('TRACKING','REFERENCE') else '#ffd179',True)
    if state=='TRACKING' and info.get('total_ok') in (False,'False'):
        label(1125,13,'CHECK TOTAL',16,'#ffd179',True)
    if state=='REFERENCE' and info.get('detail')=='Automatic reference texture mask':
        event='Automatic specimen mask · see reference_mask.png'
    if state=='UNAVAILABLE':
        event=info.get('detail') or event
    label(641,39,event[:55],19,'#ffb5c9' if 'OPENING' in event or 'CRACK' in event else 'white',True)
    label(22,90,'Reference   /   '+LAYERS[mode],21,INK,True)
    label(642,90,'Current   /   translation aligned',21,INK,True)
    if f is not None and mode==32:
        label(372,93,'Exploratory · r1 to r2',15,PINK,True)
    elif f is not None and mode>=20 and 'dic_shear' in f:
        checked=int(f['dic_checked'].sum())
        note='Coarse fit · diagnostic only' if bool(f['dic_coarse']) else f'DIC checks  {checked} sites'
        if mode==31:
            a,b=f.get('period_px',(0,0))
            note=f'Period X/Y  {a or "—"} / {b or "—"} px'
        if mode in (29,30):
            checked=info.get('s1_checked_sites') or 0
            note=f'S1 recheck  {checked} sites'
        label(378,93,note,15,GREEN if checked else PINK,True)
    elif f is not None and not np.any(f['reliable']):
        label(355,94,'No strain passed screening',15,PINK,True)
    if f is not None and mode!=32:
        r=int(f.get('strain_radius',2))
        shape=str(f.get('strain_shape','square'))
        note='   Q3 proxy' if (r,shape)!=(2,'square') else ''
        label(975,94,f'{shape} r{r}  /  {20*r} px'+note,14,MUTED)
    for left in (22,642):
        d.rectangle((left,127,left+594,513),fill='#162936')
    if ref is not None:
        from .inspect_feature import viewport
        size=viewport(ref.shape)[2:]
        left_image=overlay(ref,f,mode,limit,disp,warnings,opacity,feature_opacity,bounds,size)
        right_image=None if cur is None else cv.resize(cur,size,interpolation=cv.INTER_AREA)
        if right_image is not None and f is not None and 'visual_packed' in f and selected(warnings,mode)&16:
            native=np.unpackbits(f['visual_packed'],axis=1,count=(cur.shape[1]+1)//2)
            mask=cv.resize(native.astype('f'),size,interpolation=cv.INTER_AREA)>0
            right_image=cv.cvtColor(right_image,cv.COLOR_GRAY2RGB)
            right_image[mask]=right_image[mask]*(1-feature_opacity)+np.array([39,232,145])*feature_opacity
        for left,a in [(22,left_image),(642,right_image)]:
            if a is None:
                continue
            thumb=Image.fromarray(a)
            thumb.thumbnail((594,386),Image.Resampling.BILINEAR)
            ox,oy=left+(594-thumb.width)//2,127+(386-thumb.height)//2
            im.paste(thumb,(ox,oy))
            if left==22 and show_feature and selection is not None:
                x,y,r=map(int,selection)
                x,y=np.int32([x,y])-origin
                scale=thumb.width/ref.shape[1]
                box=(ox+max(0,(x-r)*scale),oy+max(0,(y-r)*scale),
                     ox+min(thumb.width,(x+r)*scale),oy+min(thumb.height,(y+r)*scale))
                if min(x,y,ref.shape[0]-y,ref.shape[1]-x)>=r:
                    d.ellipse(box,outline='#fff28b',width=2)
                else:
                    d.rectangle((ox+x*scale-3,oy+y*scale-3,ox+x*scale+3,oy+y*scale+3),outline='#fff28b',width=2)
    if f is not None and mode==32 and not np.isfinite(layer(f,mode)).any():
        label(22,529,'No supported band preview for this frame.',15,PINK)
    elif f is not None and 20<=mode<=31 and 'dic_shear' not in f:
        label(22,529,'Enable affine DIC in setup and run the analysis again.',15,PINK)
    elif f is not None and mode==31 and 'period_residual_shear' not in f:
        label(22,529,'No supported periodic component available for this frame.',15,MUTED)
    elif f is not None and mode in (29,30) and 's1_checked' not in f:
        label(22,529,'Requires a direct fit, square strain radius 2 and affine DIC.',15,PINK)
    elif f is not None and mode==29 and not f['s1_checked'].any():
        label(22,529,'No S1 strain passed the additional checks.',15,PINK)
    elif f is not None and mode==28 and 'dic_stable' not in f:
        label(22,529,'Only available for coarse fits on high-noise pairs.',15,MUTED)
    elif f is not None and mode==20 and not f['dic_checked'].any():
        label(22,529,'No checked DIC strain. Raw DIC maps are for inspection only.',15,PINK)
    elif f is not None and mode in (18,19) and 'visual_sites' not in f:
        label(22,529,'Image detector unavailable in this archive. Reanalyze images.',15,PINK)
    elif f is not None and mode!=15:
        lo,hi=bounds or limits(mode,limit,disp)
        label(22,529,f"{lo:.5g}",15)
        im.paste(Image.fromarray(color(np.linspace(0,1,238)[None,:],mode)).resize((238,14)),(98,529))
        label(348,529,f'{hi:.5g}'+'  '+('px' if (9<=mode<=12 or mode in (25,26)) else 'NCC' if mode==27 else 'score' if 4<=mode<=8 or mode in (17,18,19,30) else 'strain'),15)
    x=642
    for bit,name,tint in FEATURES:
        if bit==16 and (f is None or 'visual_sites' not in f):
            continue
        if selected(warnings,mode)&bit:
            d.rectangle((x,530,x+13,543),fill=tint,outline=INK)
            label(x+20,529,name,15,INK,True)
            x+=38+int(d.textlength(name,font=font(15,True)))
    shear_card=('Trusted shear · p95',fmt(info.get('shear_p95'),5))
    count_card=('Usable gauges',fmt(info.get('usable')))
    if f is not None and 20<=mode<=31 and 'dic_shear' in f:
        use_cnn=mode in (29,30)
        support=f.get('s1_checked') if use_cnn else f['dic_checked']
        source='S1' if use_cnn else 'DIC'
        values=f['max_shear'] if use_cnn else f['dic_shear']
        selected_values=values[support] if support is not None else []
        shear_card=(source+' checked · p95',fmt(np.percentile(selected_values,95),5) if len(selected_values) else '—')
        count_card=(source+' checked fraction',fmt(len(selected_values)/max(1,int(np.isfinite(values).sum()))) if support is not None else '—')
    for i,(name,value) in enumerate([
        ('Common motion · px',fmt(info.get('common_x'),2)+' , '+fmt(info.get('common_y'),2)),
        shear_card,count_card,
        ('Blur fraction',fmt(info.get('blur'))),
        ('Analysis · ms',fmt(info.get('analysis_ms'),0)),
        ('Files queued',str(info.get('backlog',0)))]):
        x=22+206*i
        d.rectangle((x,564,x+194,635),fill='white')
        label(x+10,574,name,15,MUTED)
        label(x+10,600,value,20,INK,True)
    label(22,650,'S1 / Q3 confidence',17,INK,True)
    label(232,651,'Step',15,'#bd5500',True)
    label(310,651,'Total vector',15,GREEN,True)
    label(440,651,'Strain',15,'#6445af',True)
    cmin,cmax=graph_range(history,('step_conf','vector_conf','strain_conf'),(0.,1.),auto_graphs)
    for v in (cmin,(cmin+cmax)/2,cmax):
        y=780-round(90*(v-cmin)/(cmax-cmin))
        label(22,y-8,f'{v:.3g}',13,MUTED)
        d.line((72,y,607,y),fill='#bfcfd2')
    for k,c in [('step_conf','#bd5500'),('vector_conf',GREEN),('strain_conf','#6445af')]:
        prev=None
        for i,r in enumerate(history[-100:]):
            if r.get(k) in (None,'') or not np.isfinite(r[k]):
                prev=None
                continue
            pt=(72+int(i*535/max(1,min(100,len(history))-1)),780-round(90*(r[k]-cmin)/(cmax-cmin)))
            if prev:
                d.line([prev,pt],fill=c,width=3)
            d.ellipse((pt[0]-3,pt[1]-3,pt[0]+3,pt[1]+3),fill=c)
            prev=pt
    label(642,650,'Reference coordinates   /   pixels',17,INK,True)
    if info.get('agreement_sites') not in ('',None):
        label(934,651,f"Image sites {info['image_sites']}   /   Both {info['agreement_sites']}",15,GREEN,True)
    def pos(k):
        return f"({info[k+'_x']}, {info[k+'_y']})" if info.get(k+'_x') not in ('',None) else '—'
    label(642,681,'Peak local shear   '+fmt(info.get('hot_shear'),5)+'    at   '+pos('hot'),17)
    label(642,708,'Opening center   '+pos('event')+'     First candidate   '+(info.get('onset') or '—')[:24],16)
    label(642,737,'Force   '+fmt(info.get('force_N'),2)+' N     Travel   '+fmt(info.get('crosshead_mm'))+' mm     Time   '+fmt(info.get('timestamp_s'),2)+' s',15,MUTED)
    if mode==32:
        label(642,768,'Exploratory shear. Summaries and feature trace use the original fixed radius.',14,PINK)
    elif mode==31:
        label(642,768,'Diagnostic only. Periodic material strain can also be removed. Metrics unchanged.',14,PINK)
    elif mode>=20:
        label(642,768,'Peak location, feature trace and alerts still use the original S1 / Q3.',14,PINK)
    else:
        label(642,768,(info.get('detail') or 'Opening alerts require visual review. Strain across a gap is unreliable.')[:75],14,PINK if info.get('detail') else MUTED)
    if not show_feature:
        return im
    _,top=graph_range(history,('feature_raw','feature_shear'),(0.,limit),auto_graphs)
    d.rectangle((22,803,1236,910),fill='white')
    label(35,813,'Feature  /  shear p95',17,INK,True)
    label(224,814,'Confidence ≥ 0.80',15,GREEN,True)
    label(382,814,'Before confidence cutoff',15,MUTED)
    for k in (0,1):
        label(27,840+50*k,f'{top*(1-k):.4g}',13,MUTED)
        d.line((85,845+50*k,606,845+50*k),fill='#ccd9da')
    for key,c in [('feature_raw',MUTED),('feature_shear',GREEN)]:
        previous=None
        for i,row in enumerate(history[-100:]):
            if row.get(key) in ('',None) or not np.isfinite(row[key]):
                previous=None
                continue
            pt=(85+int(i*520/max(1,min(100,len(history))-1)),895-int(50*min(1,row[key]/top)))
            if previous:
                d.line([previous,pt],fill=c,width=2)
            d.ellipse((pt[0]-2,pt[1]-2,pt[0]+2,pt[1]+2),fill=c)
            previous=pt
    feature=' · '.join(map(str,selection)) if selection is not None else '—'
    label(642,813,'Feature x · y · radius    '+feature+' px',16,INK,True)
    label(642,844,'Screened   '+fmt(info.get('feature_shear'),5)+'     Before cutoff   '+fmt(info.get('feature_raw'),5)+'     Sites   '+str(info.get('feature_count','—')),16)
    label(642,874,'Mean strain confidence   '+fmt(info.get('feature_conf'))+'     Peak opening score   '+fmt(info.get('feature_jump')),15,MUTED)
    return im
