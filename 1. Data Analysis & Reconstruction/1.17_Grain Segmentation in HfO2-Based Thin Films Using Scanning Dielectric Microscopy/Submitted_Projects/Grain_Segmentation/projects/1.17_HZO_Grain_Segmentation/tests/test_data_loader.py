from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.data_loader import (
    build_dataset_inventory,
    build_quality_report,
    channel_completeness_report,
    discover_tiff_files,
    extract_tiff_metadata,
    identify_channel,
)


@pytest.fixture()
def synthetic_dataset(tmp_path: Path) -> Path:
    directory = tmp_path / "ExampleMaterial" / "Position 1" / "SDM"
    directory.mkdir(parents=True)
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    tifffile.imwrite(directory / "scan_Aux4_Backward_001.tiff", image)
    tifffile.imwrite(directory / "scan_Aux5_Backward_001.tif", image + 1)
    tifffile.imwrite(directory / "scan_Z Height_Backward_001.tiff", image + 2)
    tifffile.imwrite(directory / "scan_KPFM Potential_Backward_001.tiff", image + 3)
    return tmp_path


def test_discover_tiffs_and_identify_channels(synthetic_dataset: Path) -> None:
    files = discover_tiff_files(synthetic_dataset)
    assert len(files) == 4
    assert identify_channel(files[0]) in {"Aux4", "Aux5", "Z Height", "KPFM Potential"}
    assert identify_channel("unlabelled.tiff") == "Unknown"


def test_extract_metadata_preserves_raw_statistics(synthetic_dataset: Path) -> None:
    path = next(synthetic_dataset.rglob("*Aux4*.tiff"))
    metadata = extract_tiff_metadata(path, synthetic_dataset)
    assert metadata["shape"] == (4, 4)
    assert metadata["dtype"] == "uint8"
    assert metadata["bits_per_sample"] == 8
    assert metadata["minimum"] == 0.0
    assert metadata["maximum"] == 15.0
    assert metadata["material"] == "ExampleMaterial"
    assert metadata["position"] == "Position 1"


def test_inventory_and_completeness_report(synthetic_dataset: Path) -> None:
    inventory = build_dataset_inventory(synthetic_dataset)
    report = channel_completeness_report(inventory)
    assert len(inventory) == 4
    assert report.loc[0, "complete"]
    assert report.loc[0, "sequence_consistent"]
    assert report.loc[0, "dimensions_consistent"]


def test_quality_report_detects_constant_image(tmp_path: Path) -> None:
    directory = tmp_path / "M" / "Position 1"
    directory.mkdir(parents=True)
    path = directory / "constant_Aux4_003.tiff"
    tifffile.imwrite(path, np.full((3, 3), 9, dtype=np.uint8))
    inventory = build_dataset_inventory(tmp_path)
    quality = build_quality_report(inventory)
    assert bool(quality.loc[0, "blank_or_constant"])


def test_missing_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        extract_tiff_metadata(tmp_path / "absent.tiff")


def test_inventory_retains_unreadable_tiff_as_an_error_row(tmp_path: Path) -> None:
    invalid = tmp_path / "Material" / "Position 1" / "invalid_Aux4_001.tiff"
    invalid.parent.mkdir(parents=True)
    invalid.write_text("this is not a TIFF")
    inventory = build_dataset_inventory(tmp_path)
    assert len(inventory) == 1
    assert inventory.loc[0, "error"]
