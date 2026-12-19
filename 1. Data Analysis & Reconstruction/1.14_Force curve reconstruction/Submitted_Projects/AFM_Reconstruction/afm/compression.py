"""Offline compression. Correction rows are stored exactly. Decode trusted packets only."""

import io

import numpy as np
from pysz import sz, szConfig, szErrorBoundMode

from .metrics import errors, passed
from .sparse import fit_sparse, reveal


def archive(**kw):
    f = io.BytesIO()
    np.savez(f, **kw)
    return f.getvalue()


def read(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as d:
        return dict(d)


def predict(z, a, B, b):
    n = 2 * len(a)
    q = np.setdiff1d(np.arange(n), a)
    p = np.empty((len(z), n), "f")
    p[:, a] = z
    p[:, q] = z.astype(float) @ B + b
    return p, q


def shuffle(raw):
    return (
        np.diff(raw, axis=0, prepend=np.zeros_like(raw[:1]))
        .T.copy()
        .view("u1")
        .reshape(-1, 2)
        .T.copy()
    )


def unshuffle(buf, shape):
    delta = (
        np.frombuffer(buf, "u1")
        .reshape(2, -1)
        .T.copy()
        .view("i2")
        .reshape(shape[::-1])
        .T
    )
    return np.cumsum(delta, axis=0, dtype="i2")


def compress(x, tol=0.099):
    c = szConfig(*x.shape)
    c.errorBoundMode = szErrorBoundMode.ABS
    c.absErrorBound = tol
    return sz.compress(x.copy(), c)[0]


def encode(x, pilots, seed=114, raw=None, valid=None):
    """x contains calibrated force. Optional int16 corrections require external calibration."""
    x = np.asarray(x, dtype="f")
    raw = x if raw is None else raw
    ok = np.ones(len(x), bool) if valid is None else np.asarray(valid, bool)
    if raw.shape != x.shape or not ok[pilots].all() or not np.isfinite(x[ok]).all():
        raise ValueError("Invalid pilot, unmasked nonfinite value or mismatched input")
    a, _, B, b, _ = fit_sparse(*reveal(x, pilots, seed))
    if x.shape[1] > 256:
        raise ValueError("The compact format uses one byte per position")
    y = x[ok]
    data = compress(y[:, a].copy())
    obs = sz.decompress(data, np.float32, (len(y), len(a)))[0]
    pred, _ = predict(obs, a, B, b)
    ix = np.flatnonzero(~passed(errors(y, pred)))
    return archive(
        data=data,
        a=a.astype("u1"),
        B=B,
        b=b,
        ix=ix.astype("i4"),
        fix=raw[np.flatnonzero(ok)[ix]],
        invalid=raw[~ok],
        tol=0.099,
    )


def decode(packet, n_valid, convert=None):
    """Return valid rows in input order. convert(raw_rows, valid_indices) returns nN."""
    h = read(packet)
    a = h["a"].astype(int)
    obs = sz.decompress(h["data"], np.float32, (n_valid, len(a)))[0]
    p, _ = predict(obs, a, h["B"], h["b"])
    i = h["ix"]
    if h["fix"].dtype.kind == "i" and convert is None:
        raise ValueError("Supply the instrument conversion for integer corrections")
    p[i] = convert(h["fix"], i) if convert else h["fix"]
    return p


def baselines(x, raw):
    """Return byte counts for a complete, valid scan with a signed 16-bit source channel."""
    import zstandard as zs

    if (
        raw.dtype != np.dtype("int16")
        or raw.shape != x.shape
        or not np.isfinite(x).all()
    ):
        raise ValueError("Supply matching int16 data and finite force rows")
    block = zs.ZstdCompressor(level=6).compress(shuffle(raw).tobytes())
    if not np.array_equal(
        unshuffle(zs.ZstdDecompressor().decompress(block), raw.shape), raw
    ):
        raise ValueError("Lossless round trip failed")
    y = np.asarray(x, dtype="f")
    packet = archive(
        z=compress(y), invalid=raw[:0], method="SZ3", shape=y.shape, tolerance=0.099
    )
    restored = sz.decompress(read(packet)["z"], np.float32, y.shape)[0]
    return len(block), len(packet), errors(y, restored)
