"""The presentation-review package: its member list and its content checks. No label is read."""
import pytest

import make_presentation_package as package
from dmf import io

ROOT = io.project_root()


def members_present():
    """The package is built in the research repository; a submission copy may leave out some of its members."""
    members = package.members()
    if not all((ROOT / m).exists() for m in members if m not in package.UNTRACKED_OK):
        pytest.skip("this copy does not hold every file of the presentation package")
    return members


def test_member_list_has_no_data_no_per_step_file_and_only_named_untracked_files():
    members = members_present()
    assert len(members) == len(set(members))
    assert "reports/locked_eval_per_step.json" not in members
    assert not [m for m in members if m.startswith(package.FORBIDDEN_PREFIX) or m.endswith(package.FORBIDDEN_SUFFIX)]
    assert not [m for m in members if m.endswith(".ipynb") or m.startswith(("src/", "notebooks/"))]
    assert [m for m in members if m.startswith("release/")] == list(package.UNTRACKED_OK)
    assert all((ROOT / m).exists() for m in members if m not in package.UNTRACKED_OK)


def test_nine_slides_three_alternates_and_six_figures_each_described_once():
    members_present()
    slides = [name for name, _, _ in package.SLIDES]
    assert len(slides) == 9 and sorted(slides + [name for name, _, _ in package.ALTERNATES]) == sorted(
        p.name for p in (ROOT / "reports/video").glob("*.png"))
    assert sorted(row[0] for row in package.FIGURES) == sorted(p.name for p in (ROOT / "reports/figures").glob("final_*.png"))
    assert [shot["slide"] for shot in package.shots()] == [name for name, _, _ in package.SLIDES]


def test_audit_blocks_per_step_content_and_label_like_arrays():
    key, home = '"rank_of_' + 'selected"', "/Us" + "ers/someone/project"
    files = {"reports/a.json": ('{' + key + ': [1, 2]}').encode(), "reports/b.json": ('{"x": ' + str([3] * 30) + '}').encode(),
             "docs/c.md": f"written to {home}".encode(), "reports/locked_eval_per_step.json": b"{}", "docs/ok.md": b"fine"}
    blocking = package.audit(files, per_step_sha="0" * 64)["blocking"]
    assert any("per-step content: reports/a.json" in b for b in blocking)
    assert any("column of choices: reports/b.json" in b for b in blocking)
    assert any("local path: docs/c.md" in b for b in blocking)
    assert any("forbidden file: reports/locked_eval_per_step.json" in b for b in blocking)
    assert not any("docs/ok.md" in b for b in blocking)
