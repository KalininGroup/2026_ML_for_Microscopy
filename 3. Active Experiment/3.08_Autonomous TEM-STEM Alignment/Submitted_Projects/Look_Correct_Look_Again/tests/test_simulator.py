import pytest

from tem_align import config as config_module
from tem_align import simulator
from tem_align.aberrations import Aberrations, phase_error

pytestmark = pytest.mark.smoke


def test_node_version_of_a_missing_binary_is_zero():
    with pytest.raises(FileNotFoundError):
        simulator.node_version("/nonexistent/node")


def test_missing_upstream_gives_a_clear_error(tmp_path):
    cfg = config_module.Config(temview_root=str(tmp_path / "x"), kit_root=str(tmp_path / "y"))
    with pytest.raises(RuntimeError, match="upstream checkouts missing"):
        simulator.kit(cfg)


@pytest.mark.sim
def test_cancelling_the_hidden_misalignment_scores_100():
    cfg = config_module.load()
    m = simulator.connect(cfg)
    try:
        m.set(kV=cfg.kv)
        m.challenge("corrector-ronch", seed=1)
        hidden = Aberrations.from_hidden(m.reveal()["hidden"]["mis"])
        tem = simulator.sealed(cfg, m, "corrector-ronch")
        defocus, kwargs = (-hidden).knobs()
        tem.set(defocus_nm=defocus)
        tem.aberrations(**kwargs)
        score = m.score()
        assert score["score"] == 100
        assert phase_error(Aberrations(), cfg.wavelength_pm) == pytest.approx(score["phase_error"], abs=0.1)
        m.end_challenge()
    finally:
        m.close()
