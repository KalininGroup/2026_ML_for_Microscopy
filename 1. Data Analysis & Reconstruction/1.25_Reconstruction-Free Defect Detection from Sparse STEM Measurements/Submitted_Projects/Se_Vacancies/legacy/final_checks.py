"""Validate the local deliverable set and write a source/output checksum manifest."""
import hashlib
import json
from pathlib import Path
import nbformat
import pymupdf

root = Path(__file__).resolve().parent
notebook = nbformat.read(root / "project.ipynb", as_version=4)
code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
assert all(cell.execution_count is not None for cell in code_cells)
assert not [output for cell in code_cells for output in cell.get("outputs", []) if output.output_type == "error"]
pdf = pymupdf.open(root / "deliverables" / "project-summary.pdf")
assert len(pdf) == 2
assert all("provisional" in page.get_text().lower() for page in pdf)
media = json.loads((root / "deliverables" / "manifest.json").read_text())
assert abs(media["demo_duration_seconds"]-120) < .2
assert (root / "deliverables" / "project-demo.mp4").stat().st_size > 100_000
verification = json.loads((root / "results" / "lattice_comparison" / "verification.json").read_text())
assert verification["status"] == "PASS" and verification["metric_rows_verified"] == 40
paths = list(root.glob("*.py")) + list(root.glob("*.ps1"))
paths += [root / "lattice_config.json", root / "requirements-lock.txt", root / "project.ipynb",
          root / "deliverables" / "project-summary.pdf", root / "deliverables" / "project-demo.mp4",
          root / "results" / "lattice_comparison" / "summary.csv"]
records = []
for path in paths:
    records.append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
report = dict(status="LOCAL_PROVISIONAL_PROJECT_COMPLETE", notebook_code_cells_executed=len(code_cells),
    pdf_pages=2, demo_duration_seconds=media["demo_duration_seconds"],
    data_revision="8f4a987c78af743098459e5d467f2c1b5f5c11b3", verification=verification,
    official_result_established=False, outreach=False, submitted=False,
    unresolved=["official challenge masks/settings", "parent/sequence grouping and official splits",
                "chemical names of RGB subtypes", "physical pixel calibration and uncertainty calibration",
                "independent-acquisition generalization and repeated runtime/mask trials"],
    checksums=records)
(root / "project-completion.json").write_text(json.dumps(report, indent=2))
print(json.dumps({key: report[key] for key in ["status", "notebook_code_cells_executed", "pdf_pages", "demo_duration_seconds", "official_result_established"]}, indent=2))
