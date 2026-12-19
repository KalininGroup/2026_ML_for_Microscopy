"""Generate a self-contained, offline confidence map. Supports archived results or one user's scan."""
from pathlib import Path
import sys,base64,io,json,argparse,csv
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import numpy as np
from PIL import Image
from archive import indexed,here,unpack
from features import displacement,describe
from verify import check

def encode(z):
    lo,hi=np.percentile(z,[1,99])
    scaled=np.round(np.clip((z-lo)/max(1e-12,hi-lo),0,1)*255).astype('uint8')
    f=io.BytesIO()
    Image.fromarray(scaled).save(f,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()

def point(key,z,m,u,s,**score):
    return dict(id=int(key),z=z.round(4).tolist(),m=float(m),u=float(u),
                v=(displacement(z[None])[0]*s).round(5).tolist(),**score)

def archived(stack):
    with (here/'results/unet.csv').open(encoding='utf8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['method']=='full']
    fields=[]
    for name,g,sc,img,A,B,p in indexed('unet'):
        pp=[]
        for r in rows:
            if r['image']!=name:continue
            z=B[p['filtered'][int(r['center'])],:2]
            pp.append(point(r['cell'],z,r['estimate'],r['upper'],sc,e=float(r['error']),ok=int(r['exact'])))
        fields.append(dict(name='Sm-BFO / '+name,scale=sc,src=encode(img),points=pp))
    assert sum(len(f['points']) for f in fields)==4979
    if stack:
        import hashlib
        a=np.load(stack,allow_pickle=False)
        seal=json.loads((here/'transfer/sealed.json').read_bytes())
        assert hashlib.sha256(a.tobytes()).hexdigest()==seal['stack_hash']
        with (here/'transfer/A_unet.csv').open(encoding='utf8',newline='') as f: r2=list(csv.DictReader(f))
        for i in [0,5,10,15,20]:
            pack=unpack(here/f'transfer/unet-{i}.npz')
            pp=[]
            for r in r2:
                if r['image']!='STO'+str(i):continue
                z=pack['v'][pack['filtered'][int(r['center'])],:2]
                pp.append(point(r['cell'],z,r['estimate'],r['upper'],15.625,e=float(r['smooth_err']),ok=int(r['exact'])))
            fields.append(dict(name='SrTiO₃ / frame '+str(i),scale=15.625,src=encode(a[i]),points=pp))
    return dict(fields=fields,labeled=True,intro='U-Net predictions on linked, reference-nominated centres. Bounds missed their calibration target. The SrTiO₃ reference failed its precision check. Use these examples for review only.',
        source='Sm-BFO · Ghosh et al., Zenodo 4555979. SrTiO₃ · Pycroscopy, Zenodo 8190744, five frames compared with average A. CC BY 4.0. Intensity windows rescaled to the 1st and 99th percentiles. Fitted references are estimates. This local file contains the answers. Revealing them is a display control.')

def newscan(path,scale,weights):
    from external import readouts,detector,propose,estimate
    if path.suffix.lower()=='.npy':
        a=np.load(path,allow_pickle=False)
    else:
        with Image.open(path) as im:
            if getattr(im,'n_frames',1)!=1:raise ValueError('Provide a single frame.')
            a=np.asarray(im)
    if a.ndim!=2 or min(a.shape)<96 or max(a.shape)>1024 or a.dtype.kind not in 'iuf':
        raise ValueError('Supply one 96–1024 px grayscale image with no scale bar or annotations.')
    a=a.astype(float)
    if not np.isfinite(a).all() or a.max()<=a.min():raise ValueError('Invalid or flat pixels.')
    net,device=detector.detector(weights)
    scans=readouts(a,net,device)
    A,B=scans['unet0'],scans['unet1']
    if min(len(A),len(B))<7:raise ValueError('Too few peaks for a five-site comparison.')
    p=propose.compute(A,B)
    ix,d,px,jt=describe(a,A,B,p,scale)
    if len(ix)==0:raise ValueError('No fully linked proposals.')
    from predict import transfer,matrix
    from archive import measurements
    from evaluate import sample
    rows,F,_=measurements('unet')
    y,_,groups,names,_,_=sample(rows)
    pred=transfer('full',matrix(F,'full',names),y,groups,matrix({**d,**px,**jt},'full',np.zeros(len(ix))))
    pts=[]
    for key,(m,u) in zip(ix,pred):
        z=B[p['filtered'][key],:2]
        if np.all((z>=8)&(z<np.array(a.shape[::-1])-8)):
            pts.append(point(key,z,m,u,scale))
    if not pts:raise ValueError('No complete interior cells.')
    return dict(fields=[dict(name='Your image',scale=scale,src=encode(a),points=pts)],labeled=False,
        intro='Exploratory U-Net predictions for every fully linked interior detection. The code cannot identify chemical sites. Inspect geometry and site identities yourself. No reference was supplied.',
        source='Local analysis only. The output embeds a contrast-scaled copy of your image. Keep the HTML private. Estimates trained on fitted Sm-BFO references did not transfer reliably to SrTiO₃.')

if __name__=='__main__':
    check()
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--stack',type=Path)
    parser.add_argument('--image',type=Path)
    parser.add_argument('--pm-per-pixel',type=float,choices=(15.625,31.25))
    parser.add_argument('--weights',type=Path)
    args=parser.parse_args()
    if args.image and (not args.pm_per_pixel or not args.weights or args.stack):
        parser.error('Use --image with --pm-per-pixel and --weights only.')
    payload=newscan(args.image,args.pm_per_pixel,args.weights) if args.image else archived(args.stack)
    html=(here/'map.template').read_text(encoding='utf8').replace('__PAYLOAD__',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with args.output.open('x',encoding='utf8',newline='\n') as f:f.write(html)
    print(len(payload['fields']),'fields',sum(len(f['points']) for f in payload['fields']),'queries')
