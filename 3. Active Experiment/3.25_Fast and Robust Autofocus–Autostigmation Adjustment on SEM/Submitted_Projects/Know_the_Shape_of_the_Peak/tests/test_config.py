import pytest

from semafas import config as config_module

pytestmark = pytest.mark.smoke


def test_default_config_loads_and_resolves_paths():
    cfg = config_module.load()
    assert cfg.path("data_root").name == "sem_fastgym_v1" and cfg.path("derived_root").name == "derived"


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("config_version: 1\nnot_a_key: 3\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        config_module.load(path)


def test_derived_data_cannot_go_into_the_raw_folder():
    with pytest.raises(ValueError, match="raw data folder"):
        config_module.Config(data_root="data/x", derived_root="data/x")
