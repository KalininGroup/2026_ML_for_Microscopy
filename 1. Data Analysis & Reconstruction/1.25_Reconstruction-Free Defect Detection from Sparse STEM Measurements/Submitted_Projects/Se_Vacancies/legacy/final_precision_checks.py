"""Final integrity checks for the expanded study and formatted reports."""
import hashlib
import json
from pathlib import Path
import nbformat
import pymupdf

root=Path(__file__).resolve().parent
notebook=nbformat.read(root/"precision_project.ipynb",as_version=4)
cells=[c for c in notebook.cells if c.cell_type=="code"]
assert all(c.execution_count is not None for c in cells)
assert not [o for c in cells for o in c.get("outputs",[]) if o.output_type=="error"]
verification=json.loads((root/"results"/"precision_comparison"/"verification.json").read_text())
assert verification["status"]=="PASS" and verification["expanded_frames"]==20
assert verification["scored_metric_rows_verified"]==644
pdf=pymupdf.open(root/"deliverables"/"precision-report.pdf")
assert len(pdf)==2
span_count=0
for page in pdf:
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines",[]):
            for span in line["spans"]:
                if span["text"].strip():
                    assert abs(span["size"]-12)<.02 and "TimesNewRoman" in span["font"]
                    span_count+=1
records=[]
paths=list(root.glob("*.py"))+list(root.glob("*.ps1"))
paths += [root/"precision_config.json",root/"precision_calibration.json",root/"precision_project.ipynb",
    root/"deliverables"/"precision-report.pdf",root/"deliverables"/"precision-report.html",
    root/"results"/"precision_comparison"/"summary.csv",root/"results"/"precision_comparison"/"reconstruction.csv"]
for path in paths:
    records.append(dict(path=path.relative_to(root).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
report=dict(status="EXPANDED_PROVISIONAL_STUDY_VERIFIED",source_images=25,development_frames=3,expanded_diagnostic_frames=20,
    notebook_code_cells_executed=len(cells),verified_metric_rows=644,report_pages=2,report_font="Times New Roman",report_font_size_pt=12,
    verified_pdf_text_spans=span_count,official_result=False,independent_acquisition_claim=False,
    public_repository_authorized=True,challenge_submission=False,participant_outreach=False,checksums=records)
(root/"precision-completion.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ["status","source_images","expanded_diagnostic_frames","verified_metric_rows","report_pages","report_font","report_font_size_pt"]},indent=2))
