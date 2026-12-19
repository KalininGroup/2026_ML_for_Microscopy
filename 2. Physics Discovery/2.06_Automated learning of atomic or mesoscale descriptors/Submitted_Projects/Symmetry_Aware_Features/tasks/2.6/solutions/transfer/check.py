"""Single synthetic stress test of learned support. No Ising test fields."""
import numpy as np
from learned import Multiscale, OFFSETS


def check():
    rng = np.random.default_rng(8145)
    x = rng.choice([-1, 1], size=(24, 32, 1)) * np.where(rng.random((24,32,32)) < .1, -1, 1)
    model = Multiscale().fit(x, np.arange(24) % 2)
    offsets = [OFFSETS[i] for i in model.active]
    assert set(offsets) == {(0,-1), (0,1)}
    f = model.transform(x)
    assert f.shape == (24,6)
    assert np.array_equal(f, model.transform(np.roll(x, (7,11), (1,2))))
    delta = abs(f - model.transform(np.rot90(x, 1, (1,2)))).max()
    assert delta > .1
    for bad in [x[0], x * 0, x[:,:2], x[:0]]:
        try:
            model.transform(bad)
        except ValueError:
            continue
        raise AssertionError('invalid input accepted')
    return dict(offsets=offsets, max_rotation_drift=float(delta), invalid_rejected=4)
