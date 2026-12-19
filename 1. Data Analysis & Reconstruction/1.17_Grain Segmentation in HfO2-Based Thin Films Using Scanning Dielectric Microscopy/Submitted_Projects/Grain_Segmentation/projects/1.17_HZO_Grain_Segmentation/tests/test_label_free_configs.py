from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "label_free"


def load(name):
    return yaml.safe_load((CFG / name).read_text())


def test_configs_parse_and_seed_blocks_are_disjoint():
    splits = load("evaluation_splits.yaml")
    seeds = splits["synthetic_seeds"]
    blocks = [range(seeds[k]["start"], seeds[k]["start"] + seeds[k]["count"]) for k in ("development", "held_out", "robustness", "scale_blocks")]
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]:
            assert not set(a) & set(b)
    folds = splits["real_data_split"]["position_cv3"]["folds"]
    held = [f["held_out"][0] for f in folds]
    assert sorted(held) == sorted(splits["fields"]["positions"])  # each position held out exactly once


def test_noise_levels_inside_measured_range_and_tracks_define_versions():
    syn = load("synthetic_benchmark.yaml")
    assert 0.06 <= syn["degradation"]["noise"]["sigma_nm"]["low"] <= syn["degradation"]["noise"]["sigma_nm"]["high"] <= 0.21
    seg = load("segmentation_track.yaml")
    assert list(seg["versions"]) == ["v0", "v1", "v2", "v3", "v4", "v5"]
    rec = load("reconstruction_track.yaml")
    assert rec["labels"]["text"] == "Reconstructed, not measured data."
