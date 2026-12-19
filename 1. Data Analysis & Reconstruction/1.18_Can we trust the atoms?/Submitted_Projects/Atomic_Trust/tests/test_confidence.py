import numpy as np
import pandas as pd

from trust118 import config
from trust118.confidence import IMG_FEATS, DomainGuard, ImageConfidence, calibration_table


def _image_frame(rng, n_scenes=60, per=12, fail_scale=1.0, offset=2.0):
    g = np.repeat(np.arange(n_scenes), per)
    z = rng.normal(0, 1, len(g))
    f1 = 1 / (1 + np.exp(-(offset + 1.2 * fail_scale * z + rng.normal(0, 0.4, len(g)))))
    df = pd.DataFrame({k: rng.normal(0, 1, len(g)) for k in IMG_FEATS})
    df["agree_raw"] = z + rng.normal(0, 0.3, len(g))
    df["f1"], df["group_id"] = f1, [f"s{i}" for i in g]
    df["method"], df["image_id"] = "m", [f"i{i}" for i in range(len(g))]
    return df


def test_image_confidence_targets_official_criterion_in_both_modes():
    rng = np.random.default_rng(1)
    # many failures -> classifier; rare failures (well above the 0.8 line) -> F1 regression
    for scale, offset, mode in ((1.0, 2.0, "classifier"), (0.5, 3.4, "f1-regression")):
        df = _image_frame(rng, fail_scale=scale, offset=offset)
        ic = ImageConfidence().fit(df)
        assert ic.mode == mode, (ic.n_fail, mode)
        test = _image_frame(rng, fail_scale=scale, offset=offset)
        p = ic.predict(test)
        y = (test.f1 >= config.FAIL_F1).astype(float)
        assert ((p >= 0) & (p <= 1)).all()
        # calibrated in the large: mean probability close to the observed success rate
        assert abs(p.mean() - y.mean()) < 0.05
        _, ece = calibration_table(p, y)
        assert ece < 0.08


def test_domain_guard_is_one_sided():
    rng = np.random.default_rng(2)
    dev = pd.DataFrame(dict(image_id=[f"d{i}" for i in range(500)], noise=rng.uniform(0.02, 0.1, 500),
                            a_raw=rng.uniform(8, 14, 500), contrast=rng.uniform(5, 20, 500)))
    g = DomainGuard().fit(dev)
    new = pd.DataFrame(dict(image_id=["clean", "noisy", "tight"], noise=[0.001, 0.5, 0.05],
                            a_raw=[30.0, 10.0, 3.0], contrast=[200.0, 1.0, 10.0]))
    f = g.flags(new).set_index("image_id")
    assert not f.loc["clean", "harder_than_dev"] and f.loc["clean", "easier_than_dev"]
    assert f.loc["noisy", "harder_than_dev"] and f.loc["tight", "harder_than_dev"]
    capped = DomainGuard.apply(np.array([0.9, 0.9, 0.9]), f.harder_than_dev.values)
    assert capped[0] == 0.9 and capped[1] == config.DOMAIN_CAP
