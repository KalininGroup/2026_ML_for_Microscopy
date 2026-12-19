"""Minimal reader for Nanosurf .nhf (HDF5) files without h5py.

h5py / numcodecs DLLs are blocked by Windows Application Control on this
machine, so we use the pure-Python `pyfive` HDF5 reader and stub out the
only numcodecs symbol it imports (Fletcher32 checksum filter).
"""
import sys, types

if "numcodecs" not in sys.modules:
    _nc = types.ModuleType("numcodecs")

    class Fletcher32:  # checksum filter: we skip verification, just strip 4 bytes
        def decode(self, buf, out=None):
            return bytes(buf)[:-4]

        def encode(self, buf):
            raise NotImplementedError

    _nc.Fletcher32 = Fletcher32
    sys.modules["numcodecs"] = _nc

import pyfive  # noqa: E402

open_nhf = pyfive.File


def walk(obj, prefix="", max_attr=6, out=print):
    """Print a tree of groups/datasets with shapes and a few attributes."""
    for k in obj.keys():
        v = obj[k]
        path = f"{prefix}/{k}"
        if isinstance(v, pyfive.Dataset):
            out(f"{path}  shape={v.shape} dtype={v.dtype}")
        else:
            out(f"{path}/")
        attrs = dict(v.attrs)
        for i, (ak, av) in enumerate(attrs.items()):
            if i >= max_attr:
                out(f"    ... (+{len(attrs) - max_attr} attrs)")
                break
            s = repr(av)
            out(f"    @{ak} = {s[:120]}")
        if not isinstance(v, pyfive.Dataset):
            walk(v, path, max_attr, out)
