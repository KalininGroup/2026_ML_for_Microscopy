"""Strict, finite, zero-based raster samples. No object-serialized user input."""
import csv,hashlib,io,json,os,re,stat
from pathlib import Path
import numpy as np
N=1024
HEADER=['x','y','value']
NUMBER=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
INTEGER=re.compile(r'[0-9]{1,4}\Z')
def bounded(path,max_bytes):
    path=Path(path)
    if not path.is_file():raise ValueError(f'Expected a regular local file at {path}.')
    with path.open('rb') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):raise ValueError('Expected a regular file.')
        data=f.read(max_bytes+1)
    if len(data)>max_bytes:raise ValueError(f'{path} exceeds the size limit of {max_bytes} bytes.')
    return data.decode('utf-8-sig')
def load_csv(path,count,expected=None):
    text=bounded(path,256+count*72)
    src=csv.reader(io.StringIO(text,newline=''),strict=True)
    if next(src,None)!=HEADER:raise ValueError('The first CSV row must be exactly x,y,value.')
    m=np.zeros((N,N),bool);z=np.full(m.shape,np.nan,np.float32)
    total=0
    for n,row in enumerate(src,2):
        if n>count+1:raise ValueError(f'Expected {count:,} data rows. Extra reading at line {n}.')
        if len(row)!=3:raise ValueError(f'Expected three fields at line {n}.')
        xx,yy,s=(v.strip() for v in row)
        if not INTEGER.fullmatch(xx) or not INTEGER.fullmatch(yy):
            raise ValueError(f'At line {n}, x and y must be zero-based integer pixel indices.')
        x,y=int(xx),int(yy)
        if max(x,y)>=N:raise ValueError(f'At line {n}, each index must be between 0 and 1023.')
        if m[y,x]:raise ValueError(f'At line {n}, repeated address ({x}, {y}).')
        if expected is not None and not expected[y,x]:raise ValueError(f'At line {n}, address ({x}, {y}) is outside the agreed mask.')
        if len(s)>40 or not NUMBER.fullmatch(s):raise ValueError(f'At line {n}, supply a finite measured value at ({x}, {y}).')
        q=float(s)
        if (q==0 and any(c in "123456789" for c in s.lower().split("e")[0])) or not np.isfinite(q) or abs(q)>1.e15 or (0<abs(q)<1.e-30):
            raise ValueError(f'At line {n}, value outside supported range. Use a consistent linear scale.')
        z[y,x]=q;m[y,x]=True;total+=1
    if total!=count:raise ValueError(f'Expected exactly {count:,} readings, got {total:,}.')
    if expected is not None and not np.array_equal(m,expected):raise ValueError('Incomplete or mismatched coordinate set.')
    return z,m
def write_csv(path,m,z=None):
    y,x=np.nonzero(m)
    with Path(path).open('x',newline='',encoding='utf8') as f:
        f.write('x,y,value\n')
        if z is None:
            f.writelines(f'{i},{j},\n' for i,j in zip(x,y))
        else:
            if not np.isfinite(z[m]).all():raise ValueError('Cannot write unmeasured samples as readings.')
            f.writelines(f'{i},{j},{v:.9g}\n' for i,j,v in zip(x,y,z[m]))
def signature(m,z=None):
    h=hashlib.sha256(np.packbits(m,bitorder='big').tobytes())
    if z is not None:h.update(np.asarray(z[m],dtype='<f4').tobytes())
    return h.hexdigest()
def json_number(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj).__name__)
def write_json(file,data):
    with Path(file).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2,default=json_number)
