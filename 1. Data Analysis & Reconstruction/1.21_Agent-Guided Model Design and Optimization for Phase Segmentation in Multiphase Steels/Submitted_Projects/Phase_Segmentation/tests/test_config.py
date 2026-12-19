import pytest

from mh3.config import B0_CONFIG, SEARCH_SPACE, keep_change, parse_setting, validate_config


def test_b0_is_valid_and_unchanged():
    assert validate_config(B0_CONFIG) == B0_CONFIG


def test_b0_values_are_in_the_menu():
    for key, value in B0_CONFIG.items():
        assert value in SEARCH_SPACE[key]


def test_missing_keys_are_filled_from_b0():
    cfg = validate_config({"loss": "focal+dice"})
    assert cfg == {**B0_CONFIG, "loss": "focal+dice"}
    assert validate_config({}) == B0_CONFIG


def test_unknown_setting_raises():
    with pytest.raises(ValueError, match="unknown setting"):
        validate_config({"optimizer": "sgd"})


def test_value_outside_menu_raises():
    with pytest.raises(ValueError, match="not in the menu"):
        validate_config({"lr": 5e-4})
    with pytest.raises(ValueError, match="not in the menu"):
        validate_config({"arch": "deeplabv3"})


def test_numbers_are_normalised():
    assert validate_config({"lr": 0.001})["lr"] == 1e-3
    assert validate_config({"crop": 256.0})["crop"] == 256


def test_parse_setting():
    assert parse_setting("lr=1e-3") == ("lr", 1e-3)
    assert parse_setting("lr=0.001") == ("lr", 1e-3)
    assert parse_setting("martensite_weight=2") == ("martensite_weight", 2)
    assert parse_setting("augment=flips+brightness") == ("augment", "flips+brightness")
    with pytest.raises(ValueError):
        parse_setting("lr=2e-3")
    with pytest.raises(ValueError):
        parse_setting("dropout=0.1")


def test_keep_rule_d4():
    best = {"iou_martensite": 0.80, "frac_mae_pp": 3.0}
    assert keep_change(best, None)[0]
    assert keep_change({"iou_martensite": 0.806, "frac_mae_pp": 3.4}, best)[0]
    assert not keep_change({"iou_martensite": 0.804, "frac_mae_pp": 2.0}, best)[0]  # gain too small
    assert not keep_change({"iou_martensite": 0.85, "frac_mae_pp": 3.6}, best)[0]   # fraction worse
