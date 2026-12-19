"""Strict packet input and observed-only floating-point contrast test."""
import numpy as np
import lattice, scan, reference
SHAPE=(1024,1024)
def array(z):
    if type(z) not in (np.ndarray,np.memmap) or z.shape!=SHAPE or z.dtype!=np.dtype('<f4') or not z.flags.c_contiguous:
        raise ValueError('Expected a C-order 1024 by 1024 little-endian float32 array')
    if np.isinf(z).any():raise ValueError('Infinity is never a valid reading or missing value')
    return z

def read(p):
    if p.suffix!='.npy' or p.is_symlink() or not p.is_file() or not (4194304<p.stat().st_size<=4205000):
        raise ValueError('Use one regular uncompressed .npy per field or packet')
    with p.open('rb') as handle:
        if handle.read(6)!=b'\x93NUMPY':raise ValueError('Invalid NumPy file')
    z=np.load(p,allow_pickle=False,mmap_mode='r',max_header_size=10000)
    if type(z) is not np.memmap or z.offset+z.nbytes!=p.stat().st_size:
        raise ValueError('Expected a single array with no trailer')
    return array(z)

def informative(values):
    """Conservative external-file check only. No changes to the studied rankings or cuts."""
    values=values.astype(np.float64)
    bound=max(1.e-10,float(np.max(np.abs(values)))*np.finfo(np.float32).eps)
    return bool(np.std(values)>32*bound)
