"""Check the original three open-format exports locally. No prior outcomes are loaded."""
from pathlib import Path
import argparse, hashlib, itertools, json, math, os, sys, io
HERE=Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
def offline(event,args):
    if event in ('socket.bind','socket.connect','socket.getaddrinfo','socket.sendto'):
        raise PermissionError('Offline analysis')
sys.addaudithook(offline)
sys.path.insert(0,str(HERE))
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,gaussian_gradient_magnitude,map_coordinates
from scipy.stats import rankdata
from cross_response import fields,train,guarded,predictions,overlap,signed_r
def require(ok,reason):
    if not ok:raise ValueError(reason)
def unique(items):
    obj=dict(items)
    require(len(obj)==len(items),'Duplicate metadata field')
    return obj
def geometry(region):
    keys=['regionXOrigin','regionYOrigin','regionWidth','regionHeight','rotationAngle']
    g=tuple(region[k]for k in keys)
    require(all(type(v)in (int,float)and math.isfinite(v)for v in g) and min(g[2:4])>0,'Invalid region coordinates')
    return g
class Files:
    def __init__(self,folder):
        require(not str(folder).startswith(('\\\\','//')),'Use a local folder')
        p=folder.absolute()
        require(not any(d.is_symlink()or d.is_junction()for d in (p,*p.parents)),'Use the actual source directory')
        self.root=p.resolve(strict=True)
        require(self.root.is_dir(),'Expected the folder containing the three exports')
        self.used={}
    def load(self,name):
        rel=Path(name)
        require(not rel.is_absolute()and not rel.drive and '..'not in rel.parts,'Invalid source name')
        p=self.root
        for part in rel.parts:
            p=p/part
            require(not p.is_symlink()and not p.is_junction(),'Unexpected link in the input path')
        require(p.is_file()and p.resolve(strict=True)==p and p.is_relative_to(self.root),'Expected a regular local file')
        require(0<p.stat().st_size<64*1024*1024,'Unexpected source size')
        content=p.read_bytes()
        digest=hashlib.sha256(content).hexdigest()
        require(self.used.setdefault(name,digest)==digest,'Input changed between reads')
        return content
    def meta(self,name):
        return json.loads(self.load(name).decode('utf-8-sig'),object_pairs_hook=unique)
    def image(self,name):
        packet=io.BytesIO(self.load(name))
        if name.endswith('.npy'):
            a=np.load(packet,allow_pickle=False)
        else:
            with Image.open(packet,formats=['TIFF'])as im:
                require(im.n_frames==1 and max(im.size)<=4096,'Unexpected frame dimensions')
                a=np.asarray(im)
        require(isinstance(a,np.ndarray)and a.ndim==2 and a.dtype.kind in 'bfiu','Expected a scalar map')
        return a.astype('f8')

def brass(data):
    meta=data.meta('Brass/metadata/cross_modal_registration.json')['eds6_to_sem5']
    def extent(d):
        a,b=meta['eds_map_extent_um'][d]
        c,e=meta['sem5_extent_um'][d]
        return a,b,c,e
    def index(d):
        a,b,c,e=extent(d)
        return (np.linspace(c,e,1000)-a)/(b-a)*89
    x=index('x');y=index('y')
    assert x.min()>=0 and y.min()>=0 and x.max()<89 and y.max()<89
    i=np.floor(x).astype(int);j=np.floor(y).astype(int)
    u=x-i;v=(y-j)[:,None]
    agree={}
    grids={}
    for el in ('Cu','Zn'):
        start='Brass/EDS/eds_'+el
        native=data.image(start+'_element_map.tif')
        saved=data.image(start+'_map_on_sem_grid.npy')
        assert native.shape==(90,90)and saved.shape==(1000,1000)
        require(np.isfinite(native).all() and np.isfinite(saved).all(),"Missing elemental signal")
        grids[el]=native
        horizontal=native[:,i]*(1-u)+native[:,i+1]*u
        rendered=horizontal[j]*(1-v)+horizontal[j+1]*v
        agree[el]=int(np.count_nonzero(rendered.astype('f4')==saved))
        assert agree[el]==saved.size
    mask=data.image('Brass/SEM_BSD_AFM/bsd_coordinate_overlap_mask.npy')
    assert mask.shape==(1000,1000)and np.isin(mask,(0,1)).all()
    def complete(d,center):
        a,b,c,e=extent(d)
        for k in range(90):
            left,right=[((a-c)+t*(b-a)/89)*999/(e-c)for t in (k-.5,k+.5)]
            if left>=center-64.5 and right<=center+63.5:
                footprint=np.flatnonzero((np.arange(1000)+.5>left)&(np.arange(1000)-.5<right))
                yield k,footprint
    seen=set();counts=[0,0,0];summary=[]
    for r,c in itertools.product((320,480,640,800),(140,300,460,620)):
        windows=list(itertools.product(complete('y',r),complete('x',c)))
        assert len(windows)==49
        full=0
        for (iy,rows),(ix,cols) in windows:
            if (iy,ix) in seen:raise RuntimeError('Repeated native measurement')
            seen.add((iy,ix))
            support=mask[np.ix_(rows,cols)]
            full+=int(support.all())
            counts[0 if support.all() else 1 if support.any() else 2]+=1
        sample=[(u[0],v[0])for u,v in windows]
        signals={k:math.fsum(float(z[ij])for ij in sample)/len(sample)for k,z in grids.items()}
        summary.append(dict(id=len(summary)+1,center_xy=[c,r],n=len(sample),fully_supported=full,
                            eligible=5*full>=4*len(sample),mean=signals))
    rank=sorted(summary,key=lambda row:(-row['mean']['Cu'],row['id']))
    def ids(rows):return ([r['id']for r in rows]+[None]*3)[:3]
    return dict(windows=summary,by_native_cu=ids(rank),with_support=ids([r for r in rank if r['eligible']]),
                interpolated_pixels_matched=agree,unique_samples=len(seen),stage_mask_full_partial_none=counts,
                recommendation='Use independent nearby landmarks to check alignment before interpreting a site.')
def wire(data):
    elements=('Cu','Nb','Sn','Ta')
    maps=[data.image('Superconducting_Wire/AFM_SEM_EDS/eds_'+el+'_60um_1000px.tif')for el in elements]
    assert all(a.shape==(1000,1000) and np.isfinite(a).all()for a in maps)
    def gradients(sigma):return [gaussian_gradient_magnitude(a,sigma)for a in maps]
    base=gradients(5)
    def variants():
        yield 'original',sum(base)
        for s in (3,7):yield 'sigma '+str(s),sum(gradients(s))
        for k,el in enumerate(elements):yield 'omit '+el,sum(t for i,t in enumerate(base)if k!=i)
        yield 'fixed gains',sum(g*t for g,t in zip((1.10,.90,1.05,.95),base,strict=True))
    blocks=list(itertools.product(np.array_split(np.arange(1000),3),repeat=2))
    record=[]
    for label,img in variants():
        scores=[float(np.percentile(img[np.ix_(r,c)],90))for r,c in blocks]
        j=int(np.argmax(scores))
        r,c=blocks[j]
        tile=img[np.ix_(r,c)]
        peak=np.unravel_index(int(tile.argmax()),tile.shape)
        mask=tile>=scores[j]
        if not record:
            origin=j;ref=mask;pos=peak
        if j!=origin or tile.shape!=ref.shape:
            record.append(dict(change=label,region=j+1,top=int(mask.sum()),retention=None,displaced=None,peak_shift_um=None))
            continue
        shifted=np.roll(mask,tuple(n//2 for n in mask.shape),axis=(0,1))
        record.append(dict(change=label,region=j+1,top=int(mask.sum()),retention=int((mask&ref).sum())/int(ref.sum()),
            displaced=int((shifted&ref).sum())/int(ref.sum()),peak_shift_um=.06*math.dist(pos,peak)))
    stable=all(t['region']==origin+1 for t in record)
    return dict(trials=record,stable_region=origin+1 if stable else None,
        recommendation='Check the original field for landmarks before transfer.' if stable else 'No stable top region.')
def polymer_survey(data,field):
    path='Polymer/'+field+'_area/SEM_BSD_AFM/'
    isfine=field=='fine'
    suffix='_processed' if isfine else ''
    def meta(label):
        item=data.meta(path+label+'.json')
        geometry(item['source_region_info'])
        require(item.get('display_normalized')is False,'Use raw quantitative layers')
        return item['source_region_info']
    ref=meta('afm_topography_trace'+suffix)
    def align(label):
        src=meta(label)
        img=data.image(path+label+'.tif')
        require(list(img.shape)==data.meta(path+label+'.json')['shape_yx'],'Map dimensions do not match the sidecar')
        assert img.shape[0]==img.shape[1]and abs(ref['rotationAngle']-src['rotationAngle'])<1e-12
        if all(ref[t]==src[t] for t in ('regionXOrigin','regionYOrigin','regionWidth','regionHeight')):
            assert img.shape==(500,500)
            return img
        def vector(coord,length):
            world=ref[coord]+(np.arange(500)+.5)*(ref[length]*.002)
            return ((world-src[coord])/src[length])*len(img)-.5
        x=vector('regionXOrigin','regionWidth')
        y=vector('regionYOrigin','regionHeight')
        i=np.floor(x).astype(int);j=np.floor(y).astype(int)
        u=x-i;v=(y-j)[:,None]
        mask=(i>=0)&(i<len(img)-1)
        mask_y=(j>=0)&(j<len(img)-1)
        i[~mask]=j[~mask_y]=0
        w=img[:,i]*(1-u)+img[:,i+1]*u
        out=w[j]*(1-v)+w[j+1]*v
        out[~(mask&mask_y[:,None])]=np.nan
        return out
    def strength(a):return gaussian_gradient_magnitude(a,2.,mode='constant',cval=np.nan)
    def smooth(a):return gaussian_filter(a,2.,mode='constant',cval=np.nan)
    def ranks(m,dx=0,dy=0):
        vals=[]
        for k in range(16):
            r=14+125*(k//4)+dy;c=14+125*(k%4)+dx
            patch=m[r:r+96,c:c+96]
            assert patch.shape==(96,96)and np.isfinite(patch).all()
            vals.append(float(np.percentile(patch,90)))
        return np.rint((rankdata(vals,method='average')-1)*2).astype(int)
    se,sw,ne,nw=[align('bsd_'+k+(''if isfine else '_broad')) for k in ('se','sw','ne','nw')]
    h=smooth((se-sw)+(ne-nw));v=smooth((se-ne)+(sw-nw))
    opposed=np.hypot(h-np.nanmedian(h),v-np.nanmedian(v))
    layers=(strength(align('sem_se_7p5kV' if isfine else 'sem_se_broad')),strength((se+sw+ne+nw)/4),
            opposed,strength(align('bsd_height_shape_from_shading' if isfine else 'bsd_height_broad')))
    total=sum(ranks(f)for f in layers)
    chosen=sorted(range(16),key=lambda i:(-total[i],i))[:3]
    # Lock this order before opening the stiffness, adhesion or AFM height arrays.
    calls=tuple(i+1 for i in chosen)
    shifts=list(itertools.product((-4,0,4),repeat=2))
    verdicts={}
    for label,name in [('height','afm_topography_{}'+suffix),('stiffness','fire_stiffness_{}'),('adhesion','fire_adhesion_{}')]:
        a,b=[strength(align(name.format(d))) for d in ('trace','retrace')]
        def pass_at(dx,dy):
            lo=np.minimum(ranks(a,dx,dy),ranks(b,dx,dy))
            return bool(16*sum(lo[chosen])>3*lo.sum())
        verdicts[label]=[pass_at(x,y)for x,y in shifts]
    common=[all(a)for a in zip(*verdicts.values(),strict=True)]
    return dict(order=calls,double_rank_total=list(map(int,total)),pass_counts={k:sum(v)for k,v in verdicts.items()},
        all_three=sum(common),tested=len(shifts),note='Gradient contrast in a nominal alignment. No material identity or absolute mechanical value is inferred.')

def nominal(data):
    path='Polymer/fine_area/SEM_BSD_AFM/'
    def read_map(name,n,unit):
        meta=data.meta(path+name+'.json')
        img=data.image(path+name+'.tif')
        require(img.shape==(n,n) and list(img.shape)==meta['shape_yx'],'Wrong geometry layer dimensions')
        require(meta.get('display_normalized')is False and meta.get('units')==unit,'Wrong height or detector units')
        return img,geometry(meta['source_region_info'])
    h,bsd=read_map('bsd_height_shape_from_shading',1000,'µm')
    directions=('ne','nw','se','sw')
    q=[read_map('bsd_'+name,1000,'')for name in directions]
    require(all(s==bsd for _,s in q),'Quadrant and reconstruction coordinates differ')
    quads=np.stack([a for a,_ in q])
    dx,dy=bsd[2]/1000,bsd[3]/1000
    require(math.isclose(dx,dy,rel_tol=1.e-9),'This procedure requires an isotropic quadrant pitch')
    fit=train(quads,h,(dx,dy))
    flags={k:bool(fit['axes'][k]['accepted'])for k in 'xy'}
    if not all(flags.values()):
        return {'fitted':False,'corner_fit':flags,'reason':'Do not score an unqualified corner fit.'}
    # No AFM signal has been read by this function during fitting.
    passes=[read_map('afm_topography_'+arm+'_processed',500,'µm')for arm in ('trace','retrace')]
    afm=passes[0][1]
    require(afm==passes[1][1]and abs(afm[4]-bsd[4])<1.e-12,'The raster rotations or AFM regions differ')
    # Common in-plane axes, with the same positive directions, are assumed here.
    native_step=(afm[2]/500,afm[3]/500)
    step=(dx,dy)
    def bsd_pixel(k,dim):
        x=afm[dim]+(k+.5)*native_step[dim]
        return int(np.rint((x-bsd[dim])/step[dim]-.5))
    def afm_pixel(t,dim):
        return ((bsd[dim]-afm[dim])+(t+.5)*step[dim])/native_step[dim]-.5
    dims=np.indices((124,124))
    acc={}
    boxes=[]
    profiles=[]
    # All four models see the same central support in both passes and all three comparisons.
    for i,(v,u)in enumerate(itertools.product((62,187,312,437),repeat=2),1):
        cx,cy=bsd_pixel(u,0),bsd_pixel(v,1)
        row={'id':i,'center_xy':[cx,cy],'afm_center_xy':[u,v],'position':'nominal','eligible':False}
        profiles.append(row)
        box=(cx-62,cy-62,cx+62,cy+62)
        reason=guarded(box,fit['training_boxes_xyxy'])
        if reason or min(box)<0 or max(box)>1000:
            row['reason']=reason or 'Missing surrounding pixels'
            continue
        if any(overlap(box,other)for other in boxes):
            row['reason']='Overlapping source windows'
            continue
        boxes.append(box)
        native=np.s_[cy-62:cy+62,cx-62:cx+62]
        keep,grids=fields(quads[:,native[0],native[1]],h[native],(dx,dy))
        center=np.s_[10:114,10:114]
        common=keep[center].copy()
        actual={}
        for shift in (0,-16,16):
            xm=afm_pixel(dims[1]+cx-62+shift,0)
            ym=afm_pixel(dims[0]+cy-62,1)
            actual[shift]=[]
            for image,_ in passes:
                data_slice=map_coordinates(image,(ym,xm),order=1,mode='constant',cval=np.nan,prefilter=False)
                band=gaussian_filter(data_slice,1.,radius=4,mode='constant',cval=np.nan)
                target=np.stack(np.gradient(band,dy,dx)[::-1],axis=-1)[center]
                common&=np.isfinite(target).all(axis=2)
                actual[shift].append(target)
        n=int(common.sum())
        row['common_pixels']=n
        if 5*n<4*104*104:
            row['reason']='Insufficient common support'
            continue
        row['eligible']=True
        channels,shape=grids['main']
        x=channels[center][common]
        components=[predictions(x,fit['axes'][k]['model'],fit['axes'][k]['single_axis_baseline'],j)
                    for j,k in enumerate('xy')]
        models={'zero':np.zeros((n,2)),'single_axis':np.column_stack([p['axis_only']for p in components]),
                'two_axis':np.column_stack([p['cross_response']for p in components]),'supplier':shape[center][common]}
        row['comparisons']={}
        for shift in actual:
            truth=np.stack([m[common]for m in actual[shift]])
            result={}
            for key,out in models.items():
                err=out[None,:,:]-truth
                require(np.isfinite(err).all(),'Missing value in a scored window')
                stats=acc.setdefault((shift,key),[0,0.,0])
                sse=float(np.sum(err**2))
                stats[0]+=int(err.size)
                stats[1]+=sse
                stats[2]+=1
                result[key]=dict(scalar_n=int(err.size),rmse=math.sqrt(sse/err.size),
                    pass_rmse=[float(np.sqrt(np.mean(ep**2)))for ep in err],
                    r_forward_xy_return_xy=[signed_r(out[:,ax],a[:,ax])for a in truth for ax in (0,1)])
            row['comparisons'][str(shift)]=result
    pooled=[dict(shift_bsd_x=delta,model=key,scalar_n=n,rmse=math.sqrt(sse/n),windows=k)
            for (delta,key),(n,sse,k) in sorted(acc.items())]
    return dict(fitted=True,corner_fit=flags,training_quadrants=fit['training_boxes_xyxy'],pitch_um=dx,
                profiles=profiles,pooled=pooled,geometry_verified=False,
                note='Only nominal pixel centers. No landmark fit or independent confirmation of position.')
def compute(d):
    b=brass(d)
    w=wire(d)
    p=nominal(d)
    s={k:polymer_survey(d,k)for k in ('fine','broad')}
    return {'brass':b,'wire':w,'polymer_nominal':p,'polymer_contrast':s,'input_count':len(d.used),
            'measurement_claim':'No physical localization, material phase or real hit rate is established.'}
def main():
    if not __debug__:raise SystemExit('Do not disable assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path,help='Local parent of Brass, Polymer and Superconducting_Wire')
    parser.add_argument('--inventory',action='store_true',help='Include relative file names and local checksums in the private output')
    args=parser.parse_args()
    data=Files(args.data)
    result=compute(data)
    if args.inventory:result['inventory']=data.used
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
