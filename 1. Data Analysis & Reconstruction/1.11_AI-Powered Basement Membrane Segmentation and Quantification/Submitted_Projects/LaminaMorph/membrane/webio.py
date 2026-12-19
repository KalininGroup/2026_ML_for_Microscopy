import h5py,io,numpy as np
from PIL import Image

def decode(blob,ext,mask=False):
    if len(blob)>100*1024**2:raise ValueError('Maximum 100 MiB per file')
    def shape(s):
        if len(s)!=2 or s[0]*s[1]>20_000_000 or min(s)<512:raise ValueError('Single grayscale plane, 512 px minimum per side, 20 MP maximum')
    if ext.lower()=='.nxs':
        with h5py.File(io.BytesIO(blob),'r') as f:
            d=f
            for key in ('entry1/measurement/event%d/image1/image_2d/real'%(2 if mask else 1)).split('/'):
                if not isinstance(d.get(key,getlink=True),h5py.HardLink):raise ValueError('Missing or linked NXS dataset')
                d=d[key]
            shape(d.shape)
            if d.is_virtual or d.external or d.dtype.kind not in 'bu' or d.dtype.itemsize>2:raise ValueError('Expected internal integer dataset')
            x=d[()]
    else:
        with Image.open(io.BytesIO(blob)) as im:
            shape(im.size)
            if getattr(im,'n_frames',1)!=1 or im.mode not in ['1','L','I;16','I;16B','I;16L']:raise ValueError('Use one grayscale plane')
            x=np.asarray(im)
    if mask:
        if not np.isin(x,[0,1,255,65535]).all():raise ValueError('Expected a binary mask')
        return (x>0).astype('uint8')
    if x.min()==x.max():raise ValueError('Constant plane')
    if x.dtype.itemsize>1:
        x=x.astype('float32');x=(x-x.min())*255/(x.max()-x.min())
    return x.astype('uint8')
