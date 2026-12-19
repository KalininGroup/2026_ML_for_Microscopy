from pathlib import Path
import zipfile,os,collections,io,numpy as np,re,hashlib
os.environ['OPENCV_LOG_LEVEL']='ERROR'
import cv2
z=zipfile.ZipFile(next(Path(os.environ['PAIR_DATA']).glob('*.zip')))
for folder in ['high','low','Clean','Noisy']:
 names=[k for k in z.namelist()if '/'+folder+'/' in k and k.endswith('.tif')]
 shapes=collections.Counter();overlay=[];tags=collections.defaultdict(set)
 for k in names:
  raw=z.read(k);im=cv2.imdecode(np.frombuffer(raw,np.uint8),-1); shapes[(im.shape,str(im.dtype))]+=1
  for key,val in re.findall(rb'(?:\n|\r)(WD|StigmatorX|StigmatorY|Dwelltime|DwellTime|StigX|StigY|PixelWidth|Voltage|LineAverage|Integrate)=([0-9.e+-]+)',raw):tags[key].add(val)
  if im.ndim==3:
   y,x=np.where(np.ptp(im[:442,:,:3],axis=2)>0)
   if len(y):overlay.append((min(y),max(y),min(x),max(x),len(y)))
 print(folder,Path(names[0]).name,shapes,len(overlay),np.min(overlay,0)if overlay else None,np.max(overlay,0)if overlay else None)
 print([(k,len(v),sorted(v)[:2])for k,v in tags.items()])

