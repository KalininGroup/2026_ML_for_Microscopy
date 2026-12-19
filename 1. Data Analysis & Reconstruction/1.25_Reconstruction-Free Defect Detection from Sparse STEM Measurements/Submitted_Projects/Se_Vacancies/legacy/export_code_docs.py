"""Prepare only authorized original code and written docs; no data/result artifact histories."""
import hashlib
import json
import re
import shutil
from pathlib import Path
import nbformat
import pymupdf

root=Path(__file__).resolve().parent
target=root/"github-code-docs"
target.mkdir(exist_ok=True)
paths=list(root.glob("*.py"))+list(root.glob("*.ps1"))
for name in ["README.md","HISTORY.md","SOURCES.md","METHODS.md","SESSION_STYLE.md","challenge-notes.md","requirements-lock.txt","lattice_config.json","precision_config.json","recall_config.json"]:
    paths.append(root/name)
for name in ["search-findings.md","label-verification.md"]:
    paths.append(root/"research"/name)
for name in ["precision-report.pdf","precision-report.html","project-summary.pdf","recall-report.pdf","recall-report.html"]:
    paths.append(root/"deliverables"/name)
for source in paths:
    destination=target/source.relative_to(root)
    assert destination.resolve().is_relative_to(target.resolve())
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,destination)
for source in root.glob("*.ipynb"):
    notebook=nbformat.read(source,as_version=4)
    for cell in notebook.cells:
        cell.metadata={}
        cell.pop("attachments",None)
        if cell.cell_type=="code":
            cell.outputs=[]
            cell.execution_count=None
    notebook.metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}}
    nbformat.write(notebook,target/source.name)
for name in ["precision-report.pdf","project-summary.pdf","recall-report.pdf"]:
    pdf=pymupdf.open(target/"deliverables"/name)
    assert not any(page.get_images(full=True) for page in pdf), "Public reports must be written documents without dataset-derived pixel images."
# Public README points to source notebooks, written reports and local reproduction, not excluded artifacts.
readme=(target/"README.md").read_text()
readme=readme.replace('[Executed expanded-study notebook]','[Expanded-study notebook (outputs cleared)]')
readme=readme.replace('- [Full detection results](results/precision_comparison/summary.csv), [reconstruction quality](results/precision_comparison/reconstruction.csv), [verification](results/precision_comparison/verification.json)', '- Complete result datasets, figures, masks and arrays remain local; the written report summarizes them. Run the scripts to regenerate them locally.')
readme=readme.replace(' and [development-only calibration](precision_calibration.json)','; development-only calibration is regenerated locally')
readme=readme.replace('The earlier captioned demo documents the five-frame v1 study; it does not describe the expanded result.', 'Dataset-derived demos and figures are not part of this code-and-documents repository.')
readme=readme.replace('Original project code and relevant reports/results are shared.', 'Original project code, cleared notebooks and relevant written reports are shared. Dataset-derived images, masks, prediction arrays and result datasets are excluded.')
readme+='\n## Publication boundary\n\nThis repository is intentionally code-and-written-documents only. Notebooks have no saved outputs or attachments. No raw/derived pixel images, sampling masks, prediction arrays, calibration-result datasets, videos or result folders are published. Written reports contain numerical summaries and source attribution. Git history starts with this curated package and does not include the earlier broad artifact package.\n'
(target/"README.md").write_text(readme)
(target/".gitignore").write_text(".venv/\n.runtime/\n__pycache__/\ndata/\nresults/\nmasks/\ngithub-repo/\ngithub-code-docs/\nresearch/author-archive/\n*.npz\n*.png\n*.mp4\n*.log\ndeliverables/previews/\nprecision_calibration.json\nprecision-completion.json\ndataset-info.json\nwse2-tree.json\n")
(target/".gitattributes").write_text("# Frozen configuration hashes require exact bytes.\n* -text\n*.pdf binary\n")
(target/".gitignore").write_text((target/".gitignore").read_text()+"recall_calibration.json\n")
patterns=[r"gh[pousr]_[A-Za-z0-9]{20,}",r"github_pat_[A-Za-z0-9_]{20,}",r"AKIA[0-9A-Z]{16}",r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",r"https://[^/\s:]+:[^/\s@]+@"]
records=[]
for path in target.rglob("*"):
    if not path.is_file() or ".git" in path.relative_to(target).parts:
        continue
    relative=path.relative_to(target)
    if relative.as_posix()=="PUBLICATION_MANIFEST.json":
        continue
    assert not any(part in ["data","results","masks",".venv",".runtime"] for part in relative.parts)
    assert path.suffix not in [".png",".jpg",".jpeg",".npz",".mp4",".npy",".zip"]
    if path.suffix!=".pdf":
        content=path.read_text(encoding="utf-8-sig")
        assert all(re.search(pattern,content) is None for pattern in patterns), str(relative)
    if path.suffix==".ipynb":
        n=nbformat.read(path,as_version=4)
        assert not any(c.get("outputs") or c.get("attachments") for c in n.cells)
    records.append(dict(path=relative.as_posix(),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(target/"PUBLICATION_MANIFEST.json").write_text(json.dumps(dict(scope="Original code, cleared notebooks and written documents only",data_artifacts_included=False,notebook_outputs_included=False,pdf_pixel_images_included=False,files=records),indent=2))
print(json.dumps(dict(path=str(target),files=len(records),bytes=sum(r["bytes"] for r in records),data_artifacts_included=False),indent=2))
