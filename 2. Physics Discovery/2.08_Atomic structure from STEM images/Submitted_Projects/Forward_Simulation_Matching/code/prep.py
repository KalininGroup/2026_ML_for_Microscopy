# Builds meta2.pkl, imgs.npy, imgs_ids.npy from the HF parquet files (run first). Paths: DATA env var or default below.
import os, io, re, numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
D=os.environ.get('STEM_DATA','../data')+'/%s-00000-of-00001.parquet'
rows=[]; imgs=[]
for s in ['train','test']:
    df=pq.read_table(D%s).to_pandas()
    for _,r in df.iterrows():
        body=r['answer'].split('. The miller')[0].strip().split('\n')
        L=[float(x) for x in body[0].split()]; A=[float(x) for x in body[1].split()]; at=[l.split()[0] for l in body[2:]]
        mi=re.search(r'\(([-\d ]+)\)',r['answer'].split('miller')[-1]); f=re.search(r'formula is (\S+)\.',r['question']).group(1)
        rid=r['id']; parts=rid.split('_'); im=Image.open(io.BytesIO(r['image']['bytes'])); arr=np.array(im.convert('L'),np.uint8); imgs.append(arr)
        rows.append(dict(split=s,id=rid,proto=rid.split('-')[0],hash=parts[0].split('-',1)[1] if '-' in parts[0] else None,sc=parts[1],miller=mi.group(1) if mi else None,
          formula=f,a=L[0],b=L[1],c=L[2],al=A[0],be=A[1],ga=A[2],n=len(at),els=''.join(sorted(set(at))),nel=len(set(at)),imsize=im.size,mode=im.mode,fmt=im.format,
          std=float(arr.std()),mx=float(arr.max()),mean=float(arr.mean()),p99=float(np.percentile(arr,99.9))))
pd.DataFrame(rows).to_pickle('meta2.pkl'); np.save('imgs.npy',np.stack(imgs)); np.save('imgs_ids.npy',np.array([r['id'] for r in rows]))
print('wrote meta2.pkl, imgs.npy, imgs_ids.npy',len(rows))
