from pathlib import Path

import numpy as np
import tifffile
import yaml

from src.segmentation.evaluation import boundary_overlap, candidate_region_statistics, mask_iou
from src.segmentation.experiment_runner import run_experiment
from src.segmentation.threshold_methods import threshold_segmentation
from src.segmentation.topology_audit import topography_robustness_audit
from src.segmentation.watershed_methods import marker_controlled_watershed


def test_threshold_methods_are_reproducible_and_handle_constant_images() -> None:
    image = np.zeros((32, 32), dtype=np.float32)
    image[8:24, 8:24] = 1
    first, details = threshold_segmentation(image, method="otsu", closing_radius=1, min_area=4)
    second, _ = threshold_segmentation(image, method="otsu", closing_radius=1, min_area=4)
    adaptive, adaptive_details = threshold_segmentation(image, method="adaptive", block_size=15, offset=0, min_area=4)
    constant, _ = threshold_segmentation(np.ones((16, 16)), method="otsu")
    assert np.array_equal(first, second)
    assert details["component_count"] == 1
    assert adaptive.shape == image.shape and adaptive_details["block_size"] == 15
    assert not constant.any()


def test_thresholding_handles_low_contrast_and_small_isolated_components() -> None:
    image = np.full((32, 32), 0.5, dtype=np.float32)
    image[5:15, 5:15] = 0.51
    image[25, 25] = 0.52
    mask, details = threshold_segmentation(image, method="otsu", min_area=4)
    assert mask.shape == image.shape
    assert details["component_count"] == 1


def test_watershed_controls_and_empty_foreground_are_safe() -> None:
    image = np.zeros((48, 48), dtype=np.float32)
    image[8:20, 8:20] = 1
    image[28:40, 28:40] = 1
    labels, details = marker_controlled_watershed(image, smoothing_sigma=1, marker_min_distance=5, min_area=4)
    empty, empty_details = marker_controlled_watershed(np.zeros((20, 20)), smoothing_sigma=1, marker_min_distance=5, min_area=4)
    assert labels.shape == image.shape
    assert details["marker_count"] >= 1
    assert labels.max() >= 1
    assert empty.max() == 0 and empty_details["marker_count"] == 0


def test_candidate_statistics_boundary_and_agreement() -> None:
    candidate = np.zeros((20, 20), dtype=bool)
    candidate[2:7, 2:7] = True
    candidate[0:2, 15:19] = True
    stats, labels, areas = candidate_region_statistics(candidate, very_small_area=10)
    assert stats["region_count"] == 2
    assert stats["border_region_count"] == 1
    assert stats["boundary_length_pixels"] > 0
    assert sorted(areas.tolist()) == [8, 25]
    assert mask_iou(labels > 0, labels > 0) == 1.0
    assert boundary_overlap(labels, labels) == 1.0


def test_candidate_statistics_preserve_adjacent_watershed_labels() -> None:
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[2:8, 2:5] = 1
    labels[2:8, 5:8] = 2
    stats, preserved, _ = candidate_region_statistics(labels)
    assert stats["region_count"] == 2
    assert preserved[3, 4] != preserved[3, 5]


def test_topography_audit_is_explicitly_parameter_sensitive() -> None:
    image = np.arange(64, dtype=np.float32).reshape(8, 8)
    rows = topography_robustness_audit(image, quantiles=[0.5, 0.75], peak_min_distances=[2, 3])
    assert len(rows) == 4
    assert {row["audit_type"] for row in rows} == {"upper_excursion_components", "local_maxima_sensitivity"}


def test_runner_writes_outputs_and_provenance(tmp_path: Path) -> None:
    project = tmp_path / "repository" / "project"
    config_dir = project / "configs"
    dataset = project / "dataset" / "HZO" / "Position 1" / "SDM"
    config_dir.mkdir(parents=True)
    dataset.mkdir(parents=True)
    image = np.zeros((32, 32), dtype=np.uint8)
    image[8:24, 8:24] = 200
    tifffile.imwrite(dataset / "sample_Z Height_Backward_001_flat_+1nm.tiff", image)
    config = {
        "dataset_root": "dataset", "output_directory": "results/phase3b_baselines", "random_seed": 0,
        "expected_shape": [32, 32], "materials": ["HZO"], "positions": ["Position 1"],
        "input_kind": "original_flattened_source_tiff", "very_small_area_pixels": 4, "display_percentiles": [1, 99],
        "threshold_grid": [
            {"id": "otsu", "method": "otsu", "opening_radius": 0, "closing_radius": 0, "min_area": 1, "fill_holes": False},
            {"id": "adaptive", "method": "adaptive", "block_size": 15, "offset": 0.0, "opening_radius": 0, "closing_radius": 0, "min_area": 1, "fill_holes": False},
        ],
        "watershed_grid": [{"id": "watershed", "smoothing_sigma": 1.0, "foreground_threshold": "otsu", "marker_min_distance": 3, "min_area": 1}],
        "selected_config_ids": {"otsu": "otsu", "adaptive": "adaptive", "watershed": "watershed"},
        "topography_audit": {"quantiles": [0.5], "peak_min_distances": [2]},
    }
    config_path = config_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    outputs = run_experiment(config_path)
    assert outputs["manifest"].exists()
    assert outputs["report"].exists()
    assert (outputs["output_root"] / "tables" / "segmentation_diagnostics.csv").exists()
    assert len(list((outputs["output_root"] / "masks").glob("*.tiff"))) == 3
