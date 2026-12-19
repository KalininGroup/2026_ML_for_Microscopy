"""Plot native raw intensity windows and measured positions in a standalone viewer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
import base64,zlib,struct
def encode(a):
    # 8-bit grayscale for viewing only. No detector inputs are replaced.
    lo,hi=np.percentile(a,[.5,99.5])
    x=(np.clip((a-lo)/(hi-lo),0.,1.)*255).astype('u1')
    def form(m,d):return struct.pack('>I',len(d))+m+d+struct.pack('>I',zlib.crc32(m+d))
    b=b'\x89PNG\r\n\x1a\n'+form(b'IHDR',struct.pack('>IIBBBBB',x.shape[1],x.shape[0],8,0,0,0,0))
    b+=form(b'IDAT',zlib.compress(b''.join(b'\x00'+v.tobytes()for v in x),8))+form(b'IEND',b'')
    return base64.b64encode(b).decode()
def coords(x):return np.round(x,5).tolist()
def make():
    records=get(here/'cells.json')
    pixels=npz(base/'images.npz');ref=npz(base/'reference.npz')
    index={(v['tag'],v['image'],int(v['cell'])):v for v in read(out/'cells.csv')}
    data={}
    for i,rec in enumerate(records):
        key=rec['image_id'];pm=rec['pm']
        image=block(pixels,'values',i).reshape(pixels['shape'][i])
        y=block(ref,'values',i)
        x=dict(pm=round(pm,4),image=encode(image),cells=rec['unit_rows'],ref=coords(y[np.array(rec['vertices'])[:,[4,0,1,2,3]]]))
        for tag in ('unet','starter'):
            src=npz(base/(tag+'.npz'))
            A=block(src,'raw',i,'r');B=block(src,'sm',i,'b')
            prop=npz(out/(tag+'-'+key+'.npz'))
            items=[]
            for unit in rec['unit_rows']:
                r=index[tag,key,unit]
                j=int(r['center'])
                raw=coords(A[prop['raw'][j],:2]) if j>=0 else []
                filt=[coords(B[k,:2])if k>=0 else None for k in prop['filtered'][j]]if j>=0 else []
                items.append([r['phase'],raw,filt,round(float(r['raw_err']),6)if raw else None,
                            round(float(r['smooth_err']),6)if r['smooth_err']else None,int(r['rank_combined']),
                            int(r['strict_switch']),int(r['exact']),int(r['switch_within'])])
            x[tag]=items
        data[key]=x
    template=(here/'viewer.template').read_text(encoding='utf8')
    content=template.replace('/*CELLS*/',json.dumps(data,separators=(',',':'),allow_nan=False))
    (here/'Inspect.html').write_bytes(content.encode('utf8'))
    print('Fields:',len(data),'cells:',sum(len(v['cells'])for v in data.values()),'bytes:',len(content))
if __name__=='__main__':make()
