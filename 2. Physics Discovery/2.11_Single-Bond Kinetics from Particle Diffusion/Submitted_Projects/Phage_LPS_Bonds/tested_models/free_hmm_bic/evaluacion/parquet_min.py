# -*- coding: utf-8 -*-
"""Lector mínimo de Parquet en Python puro + numpy (para entornos sin pyarrow).

Soporta lo que escribe pandas/pyarrow por defecto en los tracks del reto: columnas planas
INT32/INT64/FLOAT/DOUBLE/BYTE_ARRAY, páginas de datos v1 y v2, codificaciones PLAIN y
diccionario (RLE_DICTIONARY / PLAIN_DICTIONARY), niveles de definición para columnas opcionales
y compresión UNCOMPRESSED, SNAPPY o GZIP.

    from parquet_min import read_parquet
    df = read_parquet("tracks/8PXAOX.parquet")
"""
import struct
import zlib

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- Thrift compact protocol
class _TC:
    def __init__(self, buf, pos=0):
        self.b = buf; self.p = pos

    def varint(self):
        r = s = 0
        while True:
            x = self.b[self.p]; self.p += 1
            r |= (x & 0x7F) << s; s += 7
            if not x & 0x80:
                return r

    def zz(self):
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def val(self, t):
        if t in (1, 2):                 # bool true / false (en campos)
            return t == 1
        if t == 3:
            v = self.b[self.p]; self.p += 1
            return v - 256 if v > 127 else v
        if t in (4, 5, 6):
            return self.zz()
        if t == 7:
            v = struct.unpack_from("<d", self.b, self.p)[0]; self.p += 8
            return v
        if t == 8:
            n = self.varint(); v = bytes(self.b[self.p:self.p + n]); self.p += n
            return v
        if t in (9, 10):
            h = self.b[self.p]; self.p += 1
            n = h >> 4; et = h & 0x0F
            if n == 15:
                n = self.varint()
            if et in (1, 2):
                out = []
                for _ in range(n):
                    out.append(self.b[self.p] == 1); self.p += 1
                return out
            return [self.val(et) for _ in range(n)]
        if t == 11:
            n = self.varint()
            if n == 0:
                return {}
            kv = self.b[self.p]; self.p += 1
            return {self.val(kv >> 4): self.val(kv & 0x0F) for _ in range(n)}
        if t == 12:
            return self.struct()
        raise ValueError(f"tipo thrift {t}")

    def struct(self):
        out = {}; last = 0
        while True:
            h = self.b[self.p]; self.p += 1
            if h == 0:
                return out
            d = h >> 4; t = h & 0x0F
            fid = last + d if d else self.zz()
            out[fid] = self.val(t); last = fid


# ----------------------------------------------------------------- snappy (raw)
def _snappy(src):
    src = memoryview(src); p = 0
    n = s = 0
    while True:
        x = src[p]; p += 1
        n |= (x & 0x7F) << s; s += 7
        if not x & 0x80:
            break
    out = bytearray(n); o = 0; L = len(src)
    while p < L:
        tag = src[p]; p += 1; tt = tag & 3
        if tt == 0:
            ln = tag >> 2
            if ln >= 60:
                nb = ln - 59; ln = int.from_bytes(src[p:p + nb], "little"); p += nb
            ln += 1
            out[o:o + ln] = src[p:p + ln]; p += ln; o += ln
            continue
        if tt == 1:
            ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | src[p]; p += 1
        elif tt == 2:
            ln = (tag >> 2) + 1; off = src[p] | (src[p + 1] << 8); p += 2
        else:
            ln = (tag >> 2) + 1; off = int.from_bytes(src[p:p + 4], "little"); p += 4
        st = o - off
        if off >= ln:
            out[o:o + ln] = out[st:st + ln]
        else:
            for i in range(ln):
                out[o + i] = out[st + i]
        o += ln
    return bytes(out)


def _decompress(data, codec, usize):
    if codec == 0:
        return bytes(data)
    if codec == 1:
        return _snappy(data)
    if codec == 2:
        return zlib.decompress(bytes(data), 47)
    raise NotImplementedError(f"codec {codec} no soportado")


# ----------------------------------------------------------------- RLE / bit-packed hybrid
def _rle_hybrid(buf, bw, n):
    out = np.empty(n, np.int64); i = 0; p = 0
    bytew = (bw + 7) // 8
    while i < n and p < len(buf):
        h = 0; s = 0
        while True:
            x = buf[p]; p += 1
            h |= (x & 0x7F) << s; s += 7
            if not x & 0x80:
                break
        if h & 1:                                   # bit-packed: (h>>1) grupos de 8
            cnt = (h >> 1) * 8
            nbytes = (h >> 1) * bw
            raw = np.frombuffer(bytes(buf[p:p + nbytes]), np.uint8); p += nbytes
            bits = np.unpackbits(raw, bitorder="little")
            if bw:
                vals = bits[:cnt * bw].reshape(cnt, bw) @ (1 << np.arange(bw, dtype=np.int64))
            else:
                vals = np.zeros(cnt, np.int64)
            take = min(cnt, n - i); out[i:i + take] = vals[:take]; i += take
        else:
            cnt = h >> 1
            v = int.from_bytes(bytes(buf[p:p + bytew]), "little") if bytew else 0; p += bytew
            take = min(cnt, n - i); out[i:i + take] = v; i += take
    return out


_NP = {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}


def _plain(buf, ptype, n):
    if ptype in _NP:
        dt = np.dtype(_NP[ptype])
        return np.frombuffer(bytes(buf[:n * dt.itemsize]), dt).copy()
    if ptype == 6:
        out = []; p = 0
        for _ in range(n):
            ln = struct.unpack_from("<i", buf, p)[0]; p += 4
            out.append(bytes(buf[p:p + ln]).decode("utf-8")); p += ln
        return np.array(out, dtype=object)
    if ptype == 0:
        return np.unpackbits(np.frombuffer(bytes(buf), np.uint8), bitorder="little")[:n].astype(bool)
    raise NotImplementedError(f"tipo físico {ptype}")


def _read_column(b, cmeta, optional):
    ptype = cmeta[1]; codec = cmeta[4]; nvals = cmeta[5]
    start = cmeta.get(11, cmeta[9])
    if 11 in cmeta and cmeta[11] < cmeta[9]:
        start = cmeta[11]
    p = start; dic = None; parts = []; got = 0
    while got < nvals:
        tc = _TC(b, p); ph = tc.struct(); p = tc.p
        ptype_page = ph[1]; csize = ph[3]; usize = ph[2]
        body = b[p:p + csize]; p += csize
        if ptype_page == 2:                                     # diccionario
            dh = ph[7]
            dic = _plain(_decompress(body, codec, usize), ptype, dh[1])
            continue
        if ptype_page == 0:                                     # data page v1
            dh = ph[5]; n = dh[1]; enc = dh[2]
            data = memoryview(_decompress(body, codec, usize)); q = 0
            defs = None
            if optional:
                ln = struct.unpack_from("<i", data, 0)[0]; q = 4
                defs = _rle_hybrid(data[q:q + ln], 1, n); q += ln
        elif ptype_page == 3:                                   # data page v2
            dh = ph[8]; n = dh[1]; enc = dh[4]
            dl = dh.get(5, 0); rl = dh.get(6, 0)
            lv = body[:rl + dl]
            comp = dh.get(7, True)
            rest = body[rl + dl:]
            data = memoryview(_decompress(rest, codec, usize - rl - dl) if comp else bytes(rest)); q = 0
            defs = _rle_hybrid(lv[rl:rl + dl], 1, n) if (optional and dl) else None
        else:
            continue
        nn = int(defs.sum()) if defs is not None else n
        if enc in (2, 8):                                       # diccionario
            bw = data[q]; q += 1
            idx = _rle_hybrid(data[q:], bw, nn)
            vals = dic[idx]
        elif enc == 0:
            vals = _plain(data[q:], ptype, nn)
        else:
            raise NotImplementedError(f"codificación {enc}")
        if defs is not None and nn < n:
            full = np.full(n, np.nan, dtype=object if vals.dtype == object else np.float64)
            full[defs.astype(bool)] = vals
            vals = full
        parts.append(vals); got += n
    return np.concatenate(parts) if parts else np.array([])


def read_parquet(path, columns=None):
    b = open(path, "rb").read()
    assert b[:4] == b"PAR1" and b[-4:] == b"PAR1", "no es parquet"
    flen = struct.unpack("<i", b[-8:-4])[0]
    meta = _TC(b, len(b) - 8 - flen).struct()
    schema = meta[2]
    leaves = [s for s in schema[1:] if not s.get(5)]
    names = [s[4].decode() for s in leaves]
    optional = {s[4].decode(): s.get(3, 0) == 1 for s in leaves}
    cols = {n: [] for n in names}
    for rg in meta[4]:
        for cc in rg[1]:
            cm = cc[3]; name = b".".join(cm[3]).decode()
            if columns and name not in columns:
                continue
            cols[name].append(_read_column(b, cm, optional[name]))
    out = {n: np.concatenate(v) for n, v in cols.items() if v}
    return pd.DataFrame(out)


if __name__ == "__main__":
    import sys
    d = read_parquet(sys.argv[1])
    print(d.dtypes); print(d.head()); print(len(d))
