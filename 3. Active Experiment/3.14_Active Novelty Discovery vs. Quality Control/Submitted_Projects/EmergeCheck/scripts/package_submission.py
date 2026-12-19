"""Build the main and external-validation archives from the current checkout."""

import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MAIN_RESULTS = (
    "full", "full-revision", "full-opening", "coverage-cost",
    "quick-revision", "quick-superpixels", "full-superpixels", "coverage-superpixels",
    "checks-superpixels", "quick-adaptive", "full-adaptive", "recheck-adaptive",
    "quick-kernels", "full-kernels", "recheck-kernels", "improvement-tests", "refinement", "full-raster",
    "alert-cost", "unseen-faults",
)
FULL_CALL_LOGS = {"full", "full-revision", "full-opening", "external", "full-raster"}
RESULT_SUFFIXES = {".csv", ".gz", ".json", ".md", ".npz", ".png"}
COMMON_FILES = (
    ".gitignore", "LICENSE", "requirements-lock.txt", "requirements.txt",
    "challenge/README.md", "challenge/3.14. Active Novelty Discovery vs. Quality Control.pdf",
    "data/README.md", "docs/external-validation.md", "external_pzt_validation.ipynb",
)
MAIN_FILES = (
    "README.md", "novelty_vs_quality_control.ipynb", "gp_kernel_comparison.ipynb",
    "docs/experiments.md", "scripts/build_readme_figures.py", "scripts/build_submission.py", "scripts/build_video.ps1",
    "scripts/package_submission.py", "scripts/revision_submission.py", "scripts/raster_coverage.py",
    "submission/README.md", "submission/EmergeCheck_Project_Summary.pdf",
    "submission/EmergeCheck_Project_Summary.docx", "submission/pitch/README.md",
)
EXTERNAL_README = """# External PZT validation · Challenge 3.14

This package reproduces the public-data transfer check for the simulator-selected policy.

- [Setup and reproduction](docs/external-validation.md)
- [Executed notebook](external_pzt_validation.ipynb)
- [Data sources](data/README.md)
- [Published transfer results](results/external/results.md)
"""


def result_files(study):
    directory = ROOT / "results" / study
    control_name = "protocol.json" if study == "improvement-tests" else "manifest.json"
    control_file = directory / control_name
    # Require the study metadata so a missing directory cannot disappear from the ZIP.
    yield control_file
    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix not in RESULT_SUFFIXES:
            continue
        if path == control_file:
            continue
        if path.name == "calls.csv.gz" and study not in FULL_CALL_LOGS:
            continue
        yield path


def write_archive(target, paths, *, readme=None):
    paths = sorted(set(paths))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    with NamedTemporaryFile(dir=target.parent, suffix=".zip", delete=False) as stream:
        pending = Path(stream.name)
    try:
        with ZipFile(pending, mode="w", compression=ZIP_DEFLATED) as archive:
            for path in paths:
                info = ZipInfo(path.relative_to(ROOT).as_posix())
                info.compress_type = ZIP_DEFLATED
                with path.open("rb") as source, archive.open(info, mode="w") as member:
                    copyfileobj(source, member)
            if readme is not None:
                info = ZipInfo("README.md")
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, readme)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    shared = [ROOT / name for name in COMMON_FILES]
    shared.extend((ROOT / "micnovelty").glob("*.py"))
    shared.extend((ROOT / "tests").glob("test_*.py"))
    shared.extend(result_files("external"))

    main_files = [ROOT / name for name in MAIN_FILES]
    main_files.extend((ROOT / "docs/images").iterdir())
    main_files.extend((ROOT / "submission/pitch/figures").glob("*.png"))
    for study in MAIN_RESULTS:
        main_files.extend(result_files(study))
    external_files = [
        ROOT / "results/full-revision/manifest.json",
        ROOT / "results/full-revision/selection.json",
    ]

    main_zip = args.output / "microscopy_314_submission.zip"
    external_zip = args.output / "microscopy_314_public_validation.zip"
    write_archive(main_zip, [*shared, *main_files])
    write_archive(external_zip, [*shared, *external_files], readme=EXTERNAL_README)
    print(main_zip)
    print(external_zip)


if __name__ == "__main__":
    main()
