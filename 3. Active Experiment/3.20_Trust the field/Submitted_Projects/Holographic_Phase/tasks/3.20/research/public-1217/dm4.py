"""Minimal read-only DM4 (Gatan DigitalMicrograph v4) tag reader. No external deps beyond numpy.
read_tags(path) -> (flat dict of 'a.b.c' -> scalar/str/array-ref, byteorder)
image(path) -> numpy memmap of the largest ImageData.Data with Dimensions applied (frames, y, x)."""
import struct, numpy as np

SIMPLE = {2: "h", 3: "i", 4: "H", 5: "I", 6: "f", 7: "d", 8: "?", 9: "b", 10: "B", 11: "q", 12: "Q"}
NPT = {2: "i2", 3: "i4", 4: "u2", 5: "u4", 6: "f4", 7: "f8", 8: "u1", 9: "i1", 10: "u1", 11: "i8", 12: "u8"}


class ArrayRef:
    def __init__(s, offset, etype, length): s.offset, s.etype, s.length = offset, etype, length
    def __repr__(s): return f"ArrayRef(off={s.offset}, type={s.etype}, n={s.length})"


def read_tags(path):
    f = open(path, "rb")
    ver, rootlen, bo = struct.unpack(">IQI", f.read(16))
    assert ver == 4, ver
    e = "<" if bo == 1 else ">"
    out = {}

    def group(prefix):
        f.read(2)
        (n,) = struct.unpack(">Q", f.read(8))
        for i in range(n):
            t = f.read(1)[0]
            (nl,) = struct.unpack(">H", f.read(2))
            name = f.read(nl).decode("latin-1") or f"[{i}]"
            (size,) = struct.unpack(">Q", f.read(8))
            key = f"{prefix}.{name}" if prefix else name
            start = f.tell()
            if t == 20:
                group(key)
            elif t == 21:
                assert f.read(4) == b"%%%%"
                (ni,) = struct.unpack(">Q", f.read(8))
                info = struct.unpack(f">{ni}Q", f.read(8 * ni))
                try:
                    out[key] = value(info, e)
                except Exception as ex:
                    out[key] = f"<unparsed {info[:4]} {ex}>"
                f.seek(start + size)
            else:
                raise ValueError(f"bad tag type {t} at {start}")

    def value(info, e):
        k = info[0]
        if k in SIMPLE:
            c = SIMPLE[k]; return struct.unpack(e + c, f.read(struct.calcsize(c)))[0]
        if k == 18:
            return f.read(info[1] * 2).decode("utf-16-le", "replace")
        if k == 15:
            nf = info[2]; types = [info[4 + 2 * j] for j in range(nf)]
            return tuple(struct.unpack(e + SIMPLE[t], f.read(struct.calcsize(SIMPLE[t])))[0] for t in types)
        if k == 20:
            et = info[1]
            if et == 15:
                nf = info[3]; ln = info[4 + 2 * nf]
                return f"<struct-array n={ln}>"
            ln = info[2]
            if et in (4,) and ln < 512:  # ushort arrays are usually strings
                return f.read(2 * ln).decode("utf-16-le", "replace")
            ref = ArrayRef(f.tell(), et, ln)
            if ln <= 16 and et in NPT:
                return np.frombuffer(f.read(ln * np.dtype(NPT[et]).itemsize), dtype=e + NPT[et]).tolist()
            return ref
        raise ValueError(f"type {k}")

    group("")
    f.close()
    return out, e


def image(path, tags=None):
    tags, e = tags or read_tags(path)
    best = None
    for k, v in tags.items():
        if k.endswith("ImageData.Data") and isinstance(v, ArrayRef):
            if best is None or v.length > best[1].length: best = (k, v)
    k, ref = best
    base = k[: -len(".Data")]
    dims = []
    i = 0
    while f"{base}.Dimensions.[{i}]" in tags:
        dims.append(int(tags[f"{base}.Dimensions.[{i}]"])); i += 1
    shape = tuple(reversed(dims))  # DM is x-fastest
    arr = np.memmap(path, dtype=e + NPT[ref.etype], mode="r", offset=ref.offset, shape=(ref.length,))
    assert int(np.prod(shape)) == ref.length, (shape, ref.length)
    return arr.reshape(shape), base
