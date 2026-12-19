"""Optional marker timing only. No controller, study or hardware operations.

For a NumPy schedule use t = original_times + central_offsets(n, g).
Here original_times is the original strictly increasing array of observed
sample-center times, n is its size, g is the debit in seconds PER RETURN.
This shifts timestamps only. The caller must also debit g from science,
charge g to the visit and recompute subsequent starts, releases and lead.
"""
from math import isclose, isfinite
from operator import index


def central_offsets(n, g, *, mirror=False):
    """A tuple of offsets in seconds, for the original 496/465 address visits."""
    n=index(n)
    if n not in (496,465) or isinstance(g,bool) or g not in (0,1,2):
        raise ValueError("Expected 496 or 465 addresses and 0, 1 or 2 seconds.")
    m=100*int(g)
    # Delay before zero-based address i. Tied placements are reflections.
    first=(n-m+1)//2
    if mirror:
        first=n-first-m+1
    return tuple(.010*min(m,max(0,i-first+1)) for i in range(n))


def central_times(original_times, g, *, mirror=False):
    """Return shifted times without writing to the input. Requires the paid clock."""
    delay=central_offsets(len(original_times),g,mirror=mirror)
    t=tuple(float(a) for a in original_times)
    if not all(map(isfinite,t)) or not all(isclose(b-a,4/961,abs_tol=1.e-10)
                                              for a,b in zip(t,t[1:])):
        raise ValueError("Use the original 4/961 s exposure spacing exactly once.")
    return tuple(a+b for a,b in zip(t,delay))
