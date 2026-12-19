"""Dark-break detector: points are [x, y]."""
import numpy as np

XMAX, THR = 440, 0.2
WINDOW, MIN_AREA = 71, 20
LARGE_AREA, STEM_OFFSET = 10**9, (0, 0)


def smooth1d(a, sigma, axis):
    r = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = [(r, r) if i == axis else (0, 0) for i in range(a.ndim)]
    p = np.pad(a, pad, mode="symmetric")
    return np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1, axis=axis) @ k


def gaussian(a, sy, sx):
    return smooth1d(smooth1d(a, sy, 0), sx, 1)


def components(mask):
    """4-connected components as lists of (row, column)."""
    todo = set(zip(*(i.tolist() for i in np.nonzero(mask))))
    while todo:
        stack, found = [todo.pop()], []
        while stack:
            y, x = stack.pop()
            found.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in todo:
                    todo.remove(q)
                    stack.append(q)
        yield found


def detect(stack):
    im = gaussian(stack.mean(0, dtype=np.float64), 2.5, 2.5)
    p = np.pad(im, ((0, 0), (WINDOW // 2, WINDOW // 2)), mode="symmetric")
    background = np.median(np.lib.stride_tricks.sliding_window_view(p, WINDOW, axis=1), axis=-1)
    res = background - im                      # dark breaks along a line
    res[:, XMAX:] = 0
    out = []
    for comp in components(res > THR):
        if len(comp) >= MIN_AREA:
            ys, xs = np.array(comp).T
            w = res[ys, xs]
            out.append([int(round(float(np.average(xs, weights=w)))),
                        int(round(float(np.average(ys, weights=w))))])
            if len(comp) >= LARGE_AREA:
                x, y = out[-1]
                out.append([max(x + STEM_OFFSET[0], 0), max(y + STEM_OFFSET[1], 0)])
    return sorted(out, key=lambda d: (d[1], d[0]))


