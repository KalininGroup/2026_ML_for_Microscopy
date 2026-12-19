"""ctypes binding of kernel.c; compiled on first use."""
import ctypes, subprocess
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SO = _HERE / "_kernel.so"


def _load():
    src = _HERE / "kernel.c"
    if not _SO.exists() or _SO.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(_SO), str(src)], check=True)
    lib = ctypes.CDLL(str(_SO))
    f32, i32 = np.ctypeslib.ndpointer(np.float32, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
    lib.search.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           i32, i32, f32, ctypes.c_int, i32, ctypes.c_int,
                           ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
                           ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.columns.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, i32, i32, f32]
    return lib


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


def search(Fblock, kstride, K, I, J, seqs, order, ub, kidx):
    """Best (score, u, s) over gate maps seqs (U, J) and shift models kidx (S, I); Fblock: a view into F."""
    bs, bu, bss, nv = ctypes.c_float(), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
    lib().search(Fblock.ctypes.data, kstride, K, I, J, seqs, order, ub, seqs.shape[0], kidx, kidx.shape[0],
                 ctypes.byref(bs), ctypes.byref(bu), ctypes.byref(bss), ctypes.byref(nv))
    return bs.value, bu.value, bss.value, nv.value


def columns(Fblock, kstride, I, J, seq, ks):
    out = np.zeros(J, np.float32)
    lib().columns(Fblock.ctypes.data, kstride, I, J, np.ascontiguousarray(seq, np.int32),
                  np.ascontiguousarray(ks, np.int32), out)
    return out
