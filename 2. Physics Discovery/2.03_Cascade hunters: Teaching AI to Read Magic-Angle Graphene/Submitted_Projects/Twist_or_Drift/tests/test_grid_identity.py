"""Different missing solver points must never share a gate lookup table."""
import numpy as np
from chid.render import Cascade

def test_missing_interior_nodes():
    # The outer nodes and lengths coincide, but the nearest filling for zero differs.
    x,y = Cascade.__new__(Cascade),Cascade.__new__(Cascade)
    x.nu = np.array([-1.,-.1,.5,1.])
    y.nu = np.array([-1.,-.5,.1,1.])
    assert (x.nu[0],x.nu[-1],len(x.nu))==(y.nu[0],y.nu[-1],len(y.nu))
    assert x.nu.tobytes()!=y.nu.tobytes()
    for grid in (x,y):
        q = np.array([-.7,-.5,-.4,-.01,0.,.04,.2,.3,.8])
        expected = np.abs(q[:,None]-grid.nu).argmin(axis=1)
        np.testing.assert_array_equal(grid.nearest(q),expected)
    assert x.nearest(np.array([0.]))[0]!=y.nearest(np.array([0.]))[0]
