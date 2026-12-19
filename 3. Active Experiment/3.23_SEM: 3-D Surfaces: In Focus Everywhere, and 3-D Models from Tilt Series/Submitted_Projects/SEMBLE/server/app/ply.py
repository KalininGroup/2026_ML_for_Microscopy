"""Binary PLY reading and writing, and fast mesh decimation with numpy only.

Decimation is vertex clustering: vertices that fall in the same grid cell are merged. It is not the prettiest
simplification, but it is O(n), has no dependencies and is good enough for a preview in the browser.
"""
from __future__ import annotations

import numpy as np

_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def write_ply(path, V, F=None, N=None) -> None:
    """Write a binary little endian PLY. V: (n, 3) float, F: (m, 3) ints or None for a point cloud."""
    V = np.ascontiguousarray(V, dtype="<f4")
    F = np.zeros((0, 3), dtype="<u4") if F is None else np.ascontiguousarray(F, dtype="<u4")
    props = ["x", "y", "z"]
    cols = [V]
    if N is not None:
        cols.append(np.ascontiguousarray(N, dtype="<f4"))
        props += ["nx", "ny", "nz"]
    vdata = np.ascontiguousarray(np.hstack(cols), dtype="<f4")
    header = ["ply", "format binary_little_endian 1.0", "comment units: um", f"element vertex {len(V)}"]
    header += [f"property float {p}" for p in props]
    if len(F):
        header += [f"element face {len(F)}", "property list uchar uint vertex_indices"]
    header.append("end_header\n")
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(vdata.tobytes())
        if len(F):
            fd = np.empty(len(F), dtype=[("n", "u1"), ("i", "<u4", (3,))])
            fd["n"] = 3
            fd["i"] = F
            f.write(fd.tobytes())


def read_ply(path):
    """Return (V float32 (n, 3), F int64 (m, 3)). Triangles only. ASCII and binary little endian."""
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.find(b"end_header")
    if end < 0:
        raise ValueError("not a PLY file")
    nl = raw.find(b"\n", end)
    head = raw[:end].decode("ascii", "replace").splitlines()
    body = raw[nl + 1:]
    fmt = None
    elements = []  # [name, count, [(prop name, type or ("list", count type, item type))]]
    for line in head:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append([t[1], int(t[2]), []])
        elif t[0] == "property" and elements:
            if t[1] == "list":
                elements[-1][2].append((t[4], ("list", _TYPES[t[2]], _TYPES[t[3]])))
            else:
                elements[-1][2].append((t[2], _TYPES[t[1]]))
    if fmt not in ("ascii", "binary_little_endian"):
        raise ValueError(f"unsupported PLY format {fmt}")
    vel = next((e for e in elements if e[0] == "vertex"), None)
    fel = next((e for e in elements if e[0] == "face"), None)
    if vel is None:
        raise ValueError("PLY has no vertices")
    if fmt == "ascii":
        lines = body.decode("ascii", "replace").splitlines()
        names = [p[0] for p in vel[2]]
        ix = [names.index(c) for c in "xyz"]
        V = np.array([[float(x) for x in l.split()] for l in lines[:vel[1]]], dtype="f4")[:, ix]
        F = np.zeros((0, 3), dtype=np.int64)
        if fel and fel[1]:
            rows = [l.split() for l in lines[vel[1]:vel[1] + fel[1]]]
            if any(r[0] != "3" for r in rows):
                raise ValueError("only triangle faces are supported")
            F = np.array([[int(r[1]), int(r[2]), int(r[3])] for r in rows], dtype=np.int64)
        return V, F
    vdt = np.dtype([(n, "<" + t) for n, t in vel[2]])
    V_all = np.frombuffer(body, dtype=vdt, count=vel[1])
    V = np.column_stack([V_all["x"], V_all["y"], V_all["z"]]).astype("f4")
    F = np.zeros((0, 3), dtype=np.int64)
    if fel and fel[1]:
        if vel is not elements[0] or fel is not elements[1] or len(fel[2]) != 1 or fel[2][0][1][0] != "list":
            raise ValueError("unsupported PLY layout")
        _, ct, it = fel[2][0][1]
        fdt = np.dtype([("n", "<" + ct), ("i", "<" + it, (3,))])
        off = vdt.itemsize * vel[1]
        fd = np.frombuffer(body, dtype=fdt, count=fel[1], offset=off)
        if np.any(fd["n"] != 3):
            raise ValueError("only triangle faces are supported")
        F = fd["i"].astype(np.int64)
    return V, F


def decimate(V, F, cell: float):
    """Merge vertices in the same cubic cell of side `cell` (same units as V). Returns (V2, F2)."""
    V = np.asarray(V, dtype=np.float64)
    q = np.floor((V - V.min(axis=0)) / cell).astype(np.int64)
    dims = q.max(axis=0) + 1
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    V2 = np.column_stack([np.bincount(inv, weights=V[:, k], minlength=len(uniq)) for k in range(3)]) / counts[:, None]
    if len(F) == 0:
        return V2.astype("f4"), np.zeros((0, 3), dtype=np.int64)
    F2 = inv[np.asarray(F)]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = F2[ok]
    if len(F2):
        _, first = np.unique(np.sort(F2, axis=1), axis=0, return_index=True)  # drop duplicate faces
        F2 = F2[np.sort(first)]
    used, remap = np.unique(F2, return_inverse=True)
    return V2[used].astype("f4"), remap.reshape(-1, 3)


def decimate_to(V, F, target_faces: int):
    """Decimate until the face count is at or just under target_faces. Returns (V, F) (unchanged if already small)."""
    V = np.asarray(V)
    n = len(F) if len(F) else len(V)
    if n <= target_faces:
        return V, F
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) or 1.0
    lo, hi = diag / 4096, diag / 2  # cell size bounds: lo keeps many faces, hi keeps few
    best = None
    for _ in range(14):
        mid = (lo * hi) ** 0.5
        V2, F2 = decimate(V, F, mid)
        count = len(F2) if len(F) else len(V2)
        if count <= target_faces:
            best, hi = (V2, F2), mid
            if count >= 0.7 * target_faces:
                break
        else:
            lo = mid
    return best if best is not None else decimate(V, F, hi)
