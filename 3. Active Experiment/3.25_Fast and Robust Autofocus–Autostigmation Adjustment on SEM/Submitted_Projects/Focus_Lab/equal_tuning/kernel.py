"""Accelerated version of the archived bounded controller on a 4 x 4 x 4 box."""
from itertools import product
import numpy as np
from numba import njit

GRID = np.array(list(product(range(4), repeat=3)), dtype=np.int16)
# Index the relevant central seven coordinates by their offset plus three.
INDEX = ((GRID[None,:,:] - GRID[:,None,:] + 3) @ np.array([49, 7, 1])).astype(np.int32)
MENUS = ((1,), (2,1), (3,1))
SCORES = ('raw', 'half', 'blur', 'multi')
ARMS = ('classical', 'hybrid', 'zero', 'four_scale')


@njit
def action_path(scores, commands, start, mode, first, path):
    # Observations are local. Only values from requested positions can influence a move.
    seen = np.zeros(64, dtype=np.uint8)
    chosen = start
    seen[chosen] = 1
    n = 1
    path[0] = start
    guard = 0
    if mode != 0:
        for iteration in range(2):
            z = chosen // 16
            if z == 0 or z == 3:
                break
            for probe in (chosen-16, chosen+16):
                path[n] = probe
                n += 1
                seen[probe] = 1
            new = chosen
            zero = True
            if mode == 1:
                # The command table comes only from this pair's two features.
                for axis in range(3):
                    delta = int(commands[chosen,axis])
                    assert -3 <= delta <= 3
                    zero = zero and delta == 0
                    stride = (16,4,1)[axis]
                    current = (chosen // stride) % 4
                    new += (max(0, min(3, current+delta))-current)*stride
            path[n] = new
            n += 1
            chosen = new
            seen[new] = 1
            if mode == 1 and zero:
                break

    for level in range(1 if first == 1 else 2):
        inc = first if level == 0 else 1
        changed = True
        while changed and not guard:
            changed = False
            for stride in (16,4,1):
                pivot = chosen
                pos = (pivot // stride) % 4
                for direction in (-inc, inc):
                    if pos+direction < 0 or pos+direction > 3:
                        continue
                    v = pivot + direction*stride
                    if not seen[v]:
                        if n+2 > 25:  # reserve the physical return
                            guard = 1
                            break
                        path[n] = v
                        n += 1
                        seen[v] = 1
                    if scores[v] > scores[chosen]:
                        chosen = v
                        changed = True
                if guard:
                    break
    if path[n-1] != chosen:
        assert n < 25
        path[n] = chosen
        n += 1
    return n, guard


@njit
def batch(scores, jumps, mode, first):
    # Coordinates are local. k enters the metric only after all actions are complete.
    paths = np.full((64,64,25), -1, dtype=np.int8)
    counts = np.zeros((64,64,5), dtype=np.int16)
    for k in range(64):
        for r in range(64):
            trace = paths[k,r]
            n, g = action_path(scores[k], jumps[k], r, mode, first, trace)
            length = 0
            for step in range(1,n):
                for stride in (16,4,1):
                    length += abs((int(trace[step-1])//stride)%4 - (int(trace[step])//stride)%4)
            counts[k,r,0] = int(trace[n-1] == k)
            counts[k,r,1] = n
            counts[k,r,2] = length
            counts[k,r,3] = g
            counts[k,r,4] = int(trace[n-1] == k and g == 0)
    return counts, paths

