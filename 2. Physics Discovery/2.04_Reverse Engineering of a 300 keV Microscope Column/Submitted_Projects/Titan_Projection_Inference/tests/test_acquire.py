from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import acquire
from design import build_plan


class FakeOracle:
    def __init__(self):
        self.lens = {}
        self.deflector = {}
        self.specimen = True
        self.ht = 0.0
        self.acquisitions = 0

    def reset(self):
        self.lens = {}
        self.deflector = {}
        self.specimen = True
        self.ht = 0.0

    def set_lens(self, name, value):
        self.lens[name] = value

    def set_deflector(self, name, x, y):
        self.deflector[name] = (x, y)

    def set_specimen(self, inserted):
        self.specimen = bool(inserted)

    def set_ht_offset(self, volts):
        self.ht = float(volts)

    def state(self):
        return {
            "lens": dict(self.lens),
            "deflector": dict(self.deflector),
            "specimen_in": self.specimen,
            "ht_offset_V": self.ht,
            "acquisitions": self.acquisitions,
        }

    def acquire(self, exposure_s, binning):
        self.acquisitions += 1
        size = 64
        return {
            "image": np.full((size, size), self.acquisitions, dtype=np.uint32),
            "pixel_size_m": 14e-6 * binning,
            "beam_current_A": 1e-9,
            "electrons": exposure_s * 1e9,
        }


def test_run_plan_saves_images_and_manifest(tmp_path):
    plan = build_plan("L1")
    output = tmp_path / "run"
    manifest = acquire.run_plan(FakeOracle(), plan, output, plan_file="plan.json", quiet=True)

    assert manifest["status"] == "completed"
    assert len(manifest["images"]) == 37
    assert manifest["processed_settings"] == 37
    for record in manifest["images"]:
        image = np.load(output / record["path"])
        assert image.shape == (64, 64)
        assert record["commands"]["deflector"] == plan["settings"][
            int(record["setting_id"].rsplit("-", 1)[1])
        ]["commands"]["deflector"]
    loaded = json.loads((output / "manifest.json").read_text())
    assert loaded["plan_digest"] == acquire.plan_digest(plan)
    assert loaded["backend"] == "local"


def test_resume_does_not_reacquire_existing_images(tmp_path):
    plan = build_plan("L1")
    output = tmp_path / "run"
    first = FakeOracle()
    acquire.run_plan(first, plan, output, quiet=True)
    second = FakeOracle()
    manifest = acquire.run_plan(second, plan, output, quiet=True)

    assert first.acquisitions == 37
    assert second.acquisitions == 0
    assert manifest["acquired_this_run"] == 0
    assert len(manifest["images"]) == 37


def test_a_resume_that_acquires_nothing_leaves_the_manifest_byte_identical(tmp_path):
    """The manifest hash is part of the provenance of the research artifacts.

    A resume that acquires nothing must not rewrite the file: a new
    ``completed_at`` would invalidate the hash of every artifact that cites
    the manifest, without the data having changed at all.
    """
    plan = build_plan("L1")
    output = tmp_path / "run"
    acquire.run_plan(FakeOracle(), plan, output, quiet=True)
    before = (output / "manifest.json").read_bytes()

    acquire.run_plan(FakeOracle(), plan, output, quiet=True)

    assert (output / "manifest.json").read_bytes() == before


def test_a_resume_that_acquires_something_does_rewrite_the_manifest(tmp_path):
    plan = build_plan("L1")
    output = tmp_path / "run"
    acquire.run_plan(FakeOracle(), plan, output, quiet=True)
    before = (output / "manifest.json").read_bytes()

    # Remove one image from disk: the resume has to acquire it again.
    manifest = json.loads(before.decode())
    missing = manifest["images"][0]["path"]
    (output / missing).unlink()
    acquire.run_plan(FakeOracle(), plan, output, quiet=True)

    assert (output / "manifest.json").read_bytes() != before


def test_plan_change_requires_overwrite(tmp_path):
    output = tmp_path / "run"
    acquire.run_plan(FakeOracle(), build_plan("L1"), output, quiet=True)
    changed = build_plan("L1", specimen_out=True)
    with pytest.raises(RuntimeError, match="different plan"):
        acquire.run_plan(FakeOracle(), changed, output, quiet=True)

    manifest = acquire.run_plan(FakeOracle(), changed, output, overwrite=True, quiet=True)
    assert manifest["status"] == "completed"
    assert len(manifest["images"]) == 74


def test_partial_run_is_recoverable(tmp_path):
    plan = build_plan("L2")
    output = tmp_path / "run"
    first = acquire.run_plan(FakeOracle(), plan, output, limit_settings=2, quiet=True)
    assert first["status"] == "partial"
    assert first["processed_settings"] == 2

    second = acquire.run_plan(FakeOracle(), plan, output, quiet=True)
    assert second["status"] == "completed"
    assert second["processed_settings"] == 69
    assert len(second["images"]) == 69


def test_dry_run_has_no_side_effects(tmp_path):
    plan = build_plan("L1", specimen_out=True)
    result = acquire.dry_run(plan, limit_settings=2)
    assert result["settings"] == 2
    assert result["acquisitions"] == 4
    assert result["total_acquisitions"] == 74
    assert not list(tmp_path.iterdir())


def test_cli_dry_run(capsys):
    plan_path = Path("outputs/design_L1_rich.json")
    if not plan_path.exists():
        from design import save_json
        save_json(build_plan("L1"), plan_path)
    acquire.main(["--plan", str(plan_path), "--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["settings"] == 37
    assert result["acquisitions"] == 37
