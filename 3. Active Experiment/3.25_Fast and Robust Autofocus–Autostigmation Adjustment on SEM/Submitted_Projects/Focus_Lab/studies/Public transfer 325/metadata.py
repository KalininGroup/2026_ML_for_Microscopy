from pathlib import Path
import os,zipfile,collections,re,csv,hashlib
os.environ['OPENCV_LOG_LEVEL']='ERROR'
import cv2,numpy as np
P=Path(__file__).parent
def tags(raw):
 return {k.decode():float(v)for k,v in re.findall(rb'(?:\n|\r)(WD|StigmatorX|StigmatorY|Dwelltime|StageX|StageY|PixelWidth|Voltage|LineAverage|Integrate|HV|HFW|BeamCurrent|Spot|ScanRotation|Brightness|Contrast)=([0-9.e+-]+)',raw)}
def lookup(z):
 return {(Path(p).parent.name,int(re.search(r'_(\d+)\.tif',p)[1])):p for p in z.namelist() if p.endswith('.tif')}
def archive():
 f=next(Path(os.environ['PAIR_DATA']).glob('*.zip'))
 with f.open('rb') as raw:assert hashlib.file_digest(raw,'sha256').hexdigest()=='e9a34ad01690074f682811168d6da3dde37eac7ca22899f97e66c39485243ce7'
 return zipfile.ZipFile(f)
if __name__=='__main__':
 with archive()as z:
  m=lookup(z);assert len(m)==200
  rows=[]
  for a,b in [('Noisy','Clean'),('low','high')]:
   for i in range(1,51):
    left,right=[z.read(m[t,i])for t in (a,b)]
    x,y=map(tags,(left,right))
    flags=[]
    for f in (left,right):
     frame=cv2.imdecode(np.frombuffer(f,np.uint8),-1)
     flags.append(int(np.count_nonzero(np.ptp(frame[27:415,62:450,:3],axis=2))))
    rows.append(dict(mode=a,index=i,overlay=max(flags),**{k:abs(x[k]-y[k]) for k in x.keys()&y.keys()}))
   print(a,[(k,sum(r[k]!=0 for r in rows[-50:]),max(r[k]for r in rows[-50:]))for k in rows[-1]if k not in ('mode','index')])
  with (P/'paired_metadata.csv').open('w',newline='')as f:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

