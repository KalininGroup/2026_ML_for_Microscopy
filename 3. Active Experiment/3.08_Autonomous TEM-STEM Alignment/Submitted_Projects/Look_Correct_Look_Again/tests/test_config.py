import pytest

from tem_align import config as config_module

pytestmark = pytest.mark.smoke


def test_default_config_loads_and_resolves_paths():
    cfg = config_module.load()
    assert cfg.kv == 200 and cfg.path("temview_root").name == "TEM-view"


def test_parse_seeds():
    assert config_module.parse_seeds("1-3,7") == [1, 2, 3, 7]


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("config_version: 1\nnot_a_key: 3\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        config_module.load(path)


def test_overlapping_dev_and_holdout_seeds_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        config_module.Config(dev_seeds="1-10", holdout_seeds="10-20")
