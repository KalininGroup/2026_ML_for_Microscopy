"""Local data contracts, timed scanner coordinates and height measurement."""
from pathlib import Path
import csv, io, math, hashlib
import numpy as np
from scipy.ndimage import map_coordinates
from physics import require

def bytes_at(path,cap):
    path=Path(path)
    require(path.is_file() and not path.is_symlink(),'Use a regular local file.')
    with path.open('rb') as stream:data=stream.read(cap+1)
    require(0<len(data)<=cap,'Empty or oversized payload.')
    return data

def digest(data):return hashlib.sha256(data).hexdigest()

def table(raw,keys,limit):
    reader=csv.reader(io.StringIO(raw.decode('utf-8-sig')),strict=True)
    require(next(reader,None)==keys,'Expected exact header '+','.join(keys))
    rows=[]
    for row in reader:
        require(len(row)==len(keys) and len(rows)<limit,'Wrong row length or count.')
        rows.append([float(q) for q in row])
    a=np.array(rows,dtype=float)
    require(len(a)>0 and np.all(np.isfinite(a)),'Empty or nonfinite table.')
    return a

def programme(raw):
    a=table(raw,['time_s','stage_rise_K'],128)
    t,u=a.T
    require(4<=len(a) and t[0]==0 and (np.diff(t)>0).all() and t[-1]<=2048 and
            np.equal(t,np.floor(t)).all(),'Require increasing integer seconds from zero through at most 2048.')
    require(u[0]==0 and u[-1]==0 and np.min(u)==0 and 0<u.max()<=30,
            'Start and end at ambient. Maximum rise must be in (0,30] K.')
    plateau=np.flatnonzero(u==u.max())
    require(len(plateau)>=2 and np.all(np.diff(plateau)==1),'Require one constant plateau with positive duration.')
    low,high=plateau[[0,-1]]
    require((np.diff(u[:low+1])>=0).all() and (np.diff(u[high:])<=0).all(),
            'Require monotone heating and cooling.')
    return a

def surface(raw):
    stream=io.BytesIO(raw)
    version=np.lib.format.read_magic(stream)
    require(version in ((1,0),(2,0)),'Use one uncompressed NumPy v1 or v2 array.')
    read=(np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0)
    shape,fortran,dtype=read(stream,max_header_size=2048)
    require(not fortran and len(shape)==2 and min(shape)>=4 and max(shape)<=1024 and
            dtype.str in ('<f4','<f8') and stream.tell()+math.prod(shape)*dtype.itemsize==len(raw),
            'Use a 2D C-order little-endian float32/64 height surface, dimensions 4 through 1024.')
    a=np.frombuffer(raw,dtype=dtype,offset=stream.tell()).reshape(shape).astype(float)
    require(np.isfinite(a).all() and np.max(abs(a))<1e5,'Unsupported reference values in nm.')
    return a

def trajectory(raw,duration,pitch):
    require(math.isfinite(pitch) and .1<=pitch<=1000,'Use a pitch in [.1,1000] nm.')
    table_data=table(raw,['row','column','time_s','x_nm','y_nm'],256*256)
    rr,cc,tt,xx,yy=table_data.T
    require(np.min(table_data[:,:2])==0 and np.max(table_data[:,:2])<256 and
            np.equal(table_data[:,:2],np.floor(table_data[:,:2])).all(),'Require integer raster indices 0–255.')
    rows=rr.astype(int);cols=cc.astype(int);h=int(rr.max())+1;w=int(cc.max())+1
    require(min(h,w)>=2 and len(rows)==h*w and len(np.unique(rows*w+cols))==h*w,
            'Provide one time for every pixel of a rectangular grid.')
    require((np.diff(tt)>0).all() and 0<=tt[0]<tt[-1]<=duration,'Times must be unique, chronological and inside the thermal programme.')
    require((np.diff(rows)>=0).all() and np.all(abs(np.diff(cols.reshape(h,w),axis=1))==1),
            'Use rows in order and contiguous forward or reverse traces.')
    require(np.max(abs((cols-(w-1)/2)*pitch-xx))<1e-7 and
            np.max(abs((rows-(h-1)/2)*pitch-yy))<1e-7,'Use the centered common grid in nm at the declared pitch.')
    times=np.empty((h,w));times[rows,cols]=tt
    return times

def grid(shape,pitch):
    h,w=shape
    y,x=np.indices(shape,dtype=float)
    return (x-(w-1)/2)*pitch,(y-(h-1)/2)*pitch

def acquire(H,times,pitch,shift):
    """Return the two-stage acquisition model. Do not extrapolate beyond provided support."""
    require(shift.shape==times.shape+(3,) and np.isfinite(shift).all(),'Expected finite XYZ displacement per pixel.')
    xx,yy=grid(times.shape,pitch)
    def z(dx,dy):
        col=(xx+dx)/pitch+(H.shape[1]-1)/2
        row=(yy+dy)/pitch+(H.shape[0]-1)/2
        require(col.min()>=0 and col.max()<=H.shape[1]-1 and row.min()>=0 and row.max()<=H.shape[0]-1,
                'Trajectory leaves the supplied height surface. Provide a wider independently known border.')
        return map_coordinates(H,[row,col],order=1,mode='constant',cval=np.nan,prefilter=False)
    dx,dy,dz=np.moveaxis(shift,-1,0)
    expected=z(0.,0.)
    lateral=z(dx,dy)-expected
    image=expected+lateral+dz
    require(np.isfinite(image).all(),'Invalid sample. No filling or clipping permitted.')
    return dict(reference_nm=expected,distorted_nm=image,difference_nm=image-expected,
                lateral_effect_nm=lateral,vertical_effect_nm=dz,time_s=times,x_nm=xx,y_nm=yy,
                dx_nm=dx,dy_nm=dy)

def interpolate(times,trace,at):
    return np.stack([np.interp(at,times,c) for c in trace.T],axis=-1)

def rms(a):return math.sqrt(float(np.mean(np.square(a))))

def summarize(maps):
    xy=maps['lateral_effect_nm'];z=maps['vertical_effect_nm'];e=maps['difference_nm']
    cross=2*float(np.mean(xy*z))
    residual=abs(rms(e)**2-(rms(xy)**2+rms(z)**2+cross))
    require(residual<1e-9,'Lateral and vertical error did not recompose.')
    displacement=np.sqrt(maps['dx_nm']**2+maps['dy_nm']**2+z**2)
    return dict(samples=int(e.size),first_pixel_s=float(maps['time_s'].min()),
                last_pixel_s=float(maps['time_s'].max()),xyz_rms_nm=rms(displacement),
                peak_xyz_nm=float(displacement.max()),height_rms_nm=rms(e),height_mean_nm=float(e.mean()),
                lateral_height_rms_nm=rms(xy),vertical_height_rms_nm=rms(z),
                twice_lateral_vertical_product_nm2=cross,height_recomposition_residual_nm2=residual)
