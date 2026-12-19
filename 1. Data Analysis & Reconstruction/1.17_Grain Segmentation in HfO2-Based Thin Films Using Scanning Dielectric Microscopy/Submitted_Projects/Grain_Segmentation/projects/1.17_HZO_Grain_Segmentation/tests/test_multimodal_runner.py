from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from scipy.ndimage import gaussian_filter

from src.segmentation.multimodal_runner import (
    CHANNEL_SOURCES,
    count_regions,
    equivalent_diameter,
    find_channel_file,
    run,
    run_refinement,
)


def smooth_image(seed=0, size=256):
    rng = np.random.default_rng(seed)
    return np.clip(gaussian_filter(rng.random((size, size)), 3) * 600 - 150, 0, 255).astype(np.uint8)


def test_equivalent_diameter_of_a_disc():
    assert equivalent_diameter(np.pi) == pytest.approx(2.0)
    assert equivalent_diameter(0) == 0


def test_count_regions_ignores_background_and_gaps_in_label_ids():
    labels = np.array([[0, 1, 1], [5, 5, 9], [0, 0, 9]])
    assert labels.max() == 9  # the max would wrongly suggest nine regions
    assert count_regions(labels) == 3


def test_find_channel_file_requires_exactly_one_match(tmp_path):
    folder = tmp_path / "HZO" / "Position 1" / "PFM"
    folder.mkdir(parents=True)
    (folder / "260821_Aux2 In_Backward_046.tiff").write_bytes(b"x")
    assert find_channel_file(tmp_path, "HZO", "Position 1", "PFM", "Aux2 In").name.endswith("046.tiff")
    with pytest.raises(FileNotFoundError):
        find_channel_file(tmp_path, "HZO", "Position 1", "PFM", "Aux3 In")
    (folder / "260821_Aux2 In_Forward_047.tiff").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        find_channel_file(tmp_path, "HZO", "Position 1", "PFM", "Aux2 In")


def test_refined_regions_equal_retained_markers_and_merge_is_consistent():
    result = run_refinement(smooth_image())
    assert count_regions(result["refined"]) == result["retained_markers"]
    assert result["retained_markers"] <= result["raw_markers"]
    assert count_regions(result["merged"]) == count_regions(result["refined"]) - result["accepted_merges"]


def test_run_writes_outputs_and_refuses_to_overwrite(tmp_path):
    config = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "phase3b_baseline_config.yaml", encoding="utf-8"))
    config["materials"], config["positions"] = ["HZO"], ["Position 1"]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    pfm = tmp_path / "data" / "HZO" / "Position 1" / "PFM"
    pfm.mkdir(parents=True)
    tifffile.imwrite(pfm / "260821_Aux2 In_Backward_046.tiff", smooth_image(1))
    out = tmp_path / "out"
    run(tmp_path / "data", config_path, out, ["PFM Aux2"], dict(commit="test"))
    assert len(list((out / "masks" / "PFM_Aux2").glob("*.tiff"))) == len(config["threshold_grid"]) + len(config["watershed_grid"])
    assert len(list((out / "partitions" / "PFM_Aux2").glob("*.tiff"))) == 3
    counts = pd.read_csv(out / "tables" / "marker_refinement_counts.csv")
    assert (counts.refined_regions == counts.retained_markers).all()
    assert (out / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        run(tmp_path / "data", config_path, out, ["PFM Aux2"], dict(commit="test"))


def test_channel_sources_cover_sdm_and_pfm():
    assert {"SDM", "PFM"} == {modality for modality, _ in CHANNEL_SOURCES.values()}
    assert len(CHANNEL_SOURCES) == 6
