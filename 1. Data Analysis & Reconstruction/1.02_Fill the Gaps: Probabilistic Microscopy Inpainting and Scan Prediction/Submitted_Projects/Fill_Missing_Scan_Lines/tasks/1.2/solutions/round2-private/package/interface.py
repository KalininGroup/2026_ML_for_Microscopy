"""Plan the first mask or reconstruct a partial scan and return the next mask."""
import argparse
from pathlib import Path
import numpy as np
from scan import plan, reconstruct

DEFAULT = 'fixed-local'

def next_rows(h, method=DEFAULT, previous=None):
    if h < 20 or h % 4:
        raise ValueError('need a multiple of four rows, at least 20')
    policy, model = method.split('-')
    if policy not in ('fixed', 'risk', 'shift', 'anchor', 'boundary') or model not in ('linear','edge','temporal','local'):
        raise ValueError('unknown method')
    if policy in ('shift', 'anchor'):
        # Keep a regularly spaced half-budget backbone. An odd hole
        # always has two measured flanks, even inside a quiet stretch.
        keep = np.ones(h, bool)
        keep[1::4] = False
        if policy == 'shift' or previous is None:
            return keep
        from scan import anchored
        a, seen = previous
        return anchored(a, seen, keep, policy)
    context = None
    if policy in ('risk','boundary') and previous is not None:
        values, mask = previous
        context = values.mean(axis=-1), mask
    if policy == 'boundary' and context is not None:
        keep = plan((h,), h//4)
        edge = 4 * max(1, round(h/32))
        inside = slice(edge, h-edge)
        a, seen = context
        keep[inside] = plan((h-2*edge,), (h-2*edge)//4, (a[inside],seen[inside]))
        return keep
    return plan((h,), h//4, context)

def predict(measured, keep, previous=None, method=DEFAULT):
    if (keep.ndim != 1 or keep.dtype != bool or measured.ndim not in (2,3)
            or len(keep) % 4 or len(keep) < 20 or measured.shape[1] < 5 or measured.size == 0
            or len(measured) != keep.sum() or keep.sum() != len(keep)-round(len(keep)/4)
            or measured.dtype.kind not in 'iuf' or not np.isfinite(measured).all()):
        raise ValueError('need finite measured lines in row order and a 75% boolean mask')
    if previous is not None:
        old, mask = previous
        shape = (len(keep), measured.shape[1], 1 if measured.ndim==2 else measured.shape[2])
        if (old.shape != shape or mask.shape != keep.shape or mask.dtype != bool
                or mask.sum()!=keep.sum() or not np.isfinite(old[mask]).all()):
            raise ValueError('reset history at acquisition or geometry changes')
        clean = np.zeros(shape)
        clean[mask] = old[mask]
        previous = clean, mask
    pred, std, state = reconstruct(measured, keep, method.split('-')[1], previous)
    if not np.array_equal(pred[keep], measured) or not np.isfinite(pred).all() or not np.isfinite(std).all():
        raise ValueError('unsupported numeric scale')
    return dict(pred=pred, std=std, halfwidth90=1.645*std, observed=state[0], keep=keep)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--height',type=int)
    source.add_argument('--input',type=Path)
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--method',default=DEFAULT)
    parser.add_argument('output',type=Path)
    a = parser.parse_args()
    state = None
    if a.height is not None:
        if a.previous: parser.error('initial plan cannot use previous history')
        result = dict(keep=next_rows(a.height,a.method))
    else:
        if a.previous:
            with np.load(a.previous,allow_pickle=False) as old:
                state = old['observed'],old['keep']
        with np.load(a.input,allow_pickle=False) as f:
            result = predict(f['measured'],f['keep'],state,a.method)
        result['keep_next'] = next_rows(len(result['keep']),a.method,(result['observed'],result['keep']))
    with a.output.resolve().open('xb') as f:
        np.savez_compressed(f,**result)

if __name__ == '__main__': main()
