"""Shared file checks. Run with Python -I -B. No model or API access."""
from pathlib import Path
import sys, os, hashlib, datetime, json
here=Path(__file__).parent.resolve()
orig=Path(os.environ.get("EDGE_SOURCE",here.parent/"identity")).resolve()
if not (orig/'common.py').is_file(): raise SystemExit("Set EDGE_SOURCE to the identity folder")
if not __debug__: raise SystemExit("Enable assertions")
os.environ['IDENTITY_OUT']=str(orig/'outputs')
sys.path.insert(0,str(orig))
from common import H, readnp, put, npz, get, idx, checked, predictions, ground, stamp, writecsv, sets, tags, np, locked
from scipy.spatial import cKDTree
out=Path(os.environ.get("EDGE_OUT",here/"results")).resolve()
cohorts=sets[1:]
def check():
    lock=get(here/'Lock.json')
    for f,h in lock['code'].items(): assert H(here/f)==h,f
    for f,h in lock['source'].items(): assert H(orig/f)==h,f
    assert locked()==lock['source']['Lock.json']
    for ds in cohorts: checked(ds,'index.json')
    return H(here/'Lock.json')
def past(ds,tag,kind):
    sheet='scored' if kind=='scoring' else 'predictions'
    name=f'{ds}/{tag}-{kind}.npz'
    assert H(orig/'outputs'/name)==get(orig/'outputs'/(sheet+'.json'))['files'][name]
    return readnp(orig/'outputs'/name)
def other_distance(x,edges):
    """Distance to the nearest point other than i and j, from each end."""
    if len(edges)==0: return np.empty((0,2))
    if len(x)<3: return np.full((len(edges),2),np.inf)
    d,v=cKDTree(x).query(x,k=3)
    rivals=v[edges]
    valid=(rivals!=edges[:,:,None])&(rivals!=edges[:,::-1,None])
    return np.where(valid,d[edges],np.inf).min(2)
def length(x,edges):
    return np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1)
def margin(x,edges):
    return other_distance(x,edges).max(1)-length(x,edges)
