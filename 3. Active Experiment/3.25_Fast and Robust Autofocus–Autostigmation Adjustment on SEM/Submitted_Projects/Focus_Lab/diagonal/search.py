"""Controller primitives. Only an acquired setting can enter the cache."""
from itertools import product

GRID = tuple(product(range(4), repeat=3))
INDEX = {p: i for i, p in enumerate(GRID)}
STEPS = (16, 4, 1)
UNSEEN = None


def distance(i, j):
    a, b = GRID[i], GRID[j]
    return abs(a[0]-b[0])+abs(a[1]-b[1])+abs(a[2]-b[2])


TRAVEL = tuple(tuple(distance(i, j) for j in range(64)) for i in range(64))


def neighborhood(i):
    """Fixed local geometry, no scores, target or initial placement."""
    for j in range(64):
        diff = tuple(y-x for x,y in zip(GRID[i], GRID[j]))
        if max(map(abs,diff)) != 1 or sum(map(abs,diff)) < 2:
            continue
        yield j, tuple(i+d*s for d,s in zip(diff,STEPS) if d)


NEIGHBORS = tuple(tuple(neighborhood(i)) for i in range(64))


def acquire(read, seen, path, i, cap):
    assert 0 <= i < 64 and len(path) < cap
    path.append(i)
    seen[i] = read(i)


def sweep(read, seen, path, best, cap, levels):
    """Identical pivot and sign order to the original bounded search."""
    guard = False
    for inc in levels:
        changed = True
        while changed and not guard:
            changed = False
            for stride in STEPS:
                pivot = best
                pos = (pivot // stride) % 4
                for d in (-inc, inc):
                    if not 0 <= pos+d < 4:
                        continue
                    q = pivot + d*stride
                    if seen[q] is UNSEEN:
                        if len(path)+2 > cap:
                            guard = True
                            break
                        acquire(read, seen, path, q, cap)
                    if seen[q] > seen[best]:
                        changed = True
                        best = q
                if guard:
                    break
    if path[-1] != best:
        acquire(read, seen, path, best, cap)
    return guard


def baseline(read, start, cap):
    seen = [UNSEEN]*64
    path = []
    acquire(read, seen, path, start, cap)
    guard = sweep(read, seen, path, start, cap, (2,1))
    return seen, path, guard


def eligible(seen, path, guard, cap):
    if guard or len(path)+2 > cap:
        return []
    i = path[-1]
    result = []
    for q, axes in NEIGHBORS[i]:
        if seen[q] is UNSEEN:
            assert all(seen[a] is not UNSEEN for a in axes)
            loss = sum(seen[i]-seen[a] for a in axes)/len(axes)
            result.append((loss,q))
    return result


def probe(read, seen, path, q, cap):
    """One closed-loop branch. All trajectories start from separate copies."""
    seen, path = seen.copy(), path.copy()
    i = path[-1]
    assert seen[q] is UNSEEN and len(path)+2 <= cap
    acquire(read, seen, path, q, cap)
    if seen[q] <= seen[i]:
        acquire(read, seen, path, i, cap)
        return path, False, False
    guard = sweep(read, seen, path, q, cap, (1,))
    return path, guard, True

