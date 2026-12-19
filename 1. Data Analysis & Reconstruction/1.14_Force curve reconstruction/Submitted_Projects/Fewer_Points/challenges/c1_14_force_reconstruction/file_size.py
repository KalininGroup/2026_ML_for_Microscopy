"""1.14: how many megabytes are saved, measured on files that are really written and read back. For one map (both scans, everything else in the file copied unchanged):
  stored        the file of the instrument (its curves are not compressed)
  one block     the same numbers without compression, but each scan written as one block: the instrument stores every curve as a separate chunk, and the index of the chunks takes space
  gzip          the same numbers with the compression built into HDF5 (shuffle + gzip); any HDF5 program opens it, no value changes
  diff+gzip     each curve stored as differences between neighbouring samples, then the same compression; no value changes, but a running sum is needed to read it
  thin          low-pass filter, then 1 point in s, 16-bit integers as in the original, one block
  thin+gzip     both
The lossless files are compared with the original number by number. The curves of the thinned file are read back, rebuilt with the periodic cubic spline and compared with ALL the original
curves of the map: rms error in nm, median, 95 % and worst.
Usage: python file_size.py FILE.nhf STEP [--tmp FOLDER] [--drop]   -> one line per file, appended to results/file_size.jsonl; the written files are deleted"""
import argparse, json, os, time, numpy as np, h5py
from points_needed import AnyMap, lowpass, rebuild, HERE


def copy(src, dst, skip):
    """everything except the datasets in `skip`"""
    for k, v in src.attrs.items(): dst.attrs[k] = v
    for n, v in src.items():
        if v.name in skip: continue
        if isinstance(v, h5py.Group): copy(v, dst.create_group(n), skip)
        else: src.copy(v, dst, n)

def write(path, src, names, fw, p, change, **store):
    """a new file: the curves of `names` pass through `change` (line by line of pixels), the free wave `fw` is thinned in the same way"""
    with h5py.File(src) as a, h5py.File(path, 'w') as b:
        thinned = change(np.zeros((1, p), np.int16)).shape[1]; skip = set(names) | ({fw} if thinned != p else set()); copy(a, b, skip)
        for n in skip:
            d = a[n]; N = d.size // p; kw = dict(store, chunks=(min(512 * thinned, N * thinned),)) if store and N > 1 else {}; o = b.create_dataset(n, (N * thinned,), dtype=d.dtype, **kw)
            for k, v in d.attrs.items(): o.attrs[k] = v
            if thinned != p: o.attrs['points_per_curve_before_thinning'] = p
            for i in range(0, N, 4096 * 2): c = d[i * p:(i + 8192) * p].reshape(-1, p); o[i * thinned:i * thinned + len(c) * thinned] = change(c).ravel()
    return os.path.getsize(path) / 1e6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('path'); ap.add_argument('step', type=int); ap.add_argument('--tmp', default='.'); ap.add_argument('--drop', action='store_true'); a = ap.parse_args()
    M = [AnyMap(a.path, s) for s in (0, 1)]; m = M[0]; p = m.nraw; names = [q.curves.name for q in M]; s = a.step; k = np.arange(0, p, s); g = next(v for v in m.h.values() if isinstance(v, h5py.Group) and m.curves.name.startswith(v.name))
    fw = next(v.name for v in g.values() if isinstance(v, h5py.Dataset) and v.size == p); kind = m.curves.dtype; out = os.path.join(a.tmp, 'size_test.nhf'); Z = dict(compression='gzip', compression_opts=9, shuffle=True)
    cut = lambda c: np.clip(np.round(c if a.drop else lowpass(c, s)), -32768, 32767).astype(c.dtype)[:, k]; diff = lambda c: np.diff(c, axis=1, prepend=c.dtype.type(0)); undo = lambda c: np.cumsum(c, axis=1, dtype=c.dtype)
    r = dict(file=m.name, points=p, kept=len(k), step=s, recording='drop' if a.drop else 'filter', curves_MB=sum(q.curves.size * q.curves.dtype.itemsize for q in M) / 1e6, compressed_by_instrument=m.curves.compression, MB=dict(stored=os.path.getsize(a.path) / 1e6)); t0 = time.time()
    def lossless(back):
        with h5py.File(out) as h: return all(np.array_equal(back(h[q.curves.name][i * p:(i + 8192) * p].reshape(-1, p)), q.curves[i * p:(i + 8192) * p].reshape(-1, p)) for q in M for i in range(0, q.curves.size // p, 8192))
    r['MB']['one block'] = write(out, a.path, names, fw, p, lambda c: c)
    r['MB']['gzip'] = write(out, a.path, names, fw, p, lambda c: c, **Z); assert lossless(lambda c: c); AnyMap(out).rows(0, 1)
    r['MB']['diff+gzip'] = write(out, a.path, names, fw, p, diff, **Z); assert lossless(undo); r['lossless_checked'] = True
    r['MB']['thin+diff+gzip'] = write(out, a.path, names, fw, p, lambda c: diff(cut(c)), **Z); r['MB']['thin'] = write(out, a.path, names, fw, p, cut)
    E = []; W = rebuild(np.eye(len(k)), k, p, np.arange(p)).T          # the spline is linear in the kept samples: one matrix rebuilds every curve
    with h5py.File(out) as h:
        for q in M:
            for i in range(0, q.curves.size // p, 8192): y = h[q.curves.name][i * len(k):(i + 8192) * len(k)].reshape(-1, len(k)); E.append(np.sqrt(((y @ W.T - q.curves[i * p:(i + 8192) * p].reshape(-1, p)) ** 2).mean(1)) * m.nm_per_count)
    E = np.concatenate(E); r.update(curves=len(E), curve_error_nm=[float(np.median(E)), float(np.percentile(E, 95)), float(E.max())], seconds=round(time.time() - t0)); os.remove(out)
    print(json.dumps(r), flush=True); os.makedirs(HERE + '/results', exist_ok=True); open(HERE + '/results/file_size.jsonl', 'a').write(json.dumps(r) + '\n')


if __name__ == '__main__': main()
