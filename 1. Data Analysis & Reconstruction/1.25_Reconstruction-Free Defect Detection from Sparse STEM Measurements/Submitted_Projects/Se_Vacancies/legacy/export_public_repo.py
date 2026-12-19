"""Curate original code/docs/results for public GitHub; never copy credentials or raw reference archives."""
import hashlib
import json
import re
import shutil
from pathlib import Path

root=Path(__file__).resolve().parent
target=root/"github-repo"
target.mkdir(exist_ok=True)
paths=list(root.glob("*.py"))+list(root.glob("*.ps1"))+list(root.glob("*.ipynb"))
for name in ["README.md","HISTORY.md","SOURCES.md","METHODS.md","SESSION_STYLE.md","challenge-notes.md","requirements-lock.txt",
    "lattice_config.json","precision_config.json","precision_calibration.json","precision-completion.json","data_manifest.json","data_audit.json","wse2-tree.json"]:
    paths.append(root/name)
for name in ["search-findings.md","label-verification.md"]:
    paths.append(root/"research"/name)
for name in ["hackathon-tree.json","emseek-current-tree.json","fshnet-tree.json","hf-viewer-splits.json","hf-discussions.json","challenge-branches.json","zenodo-emseek.json"]:
    paths.append(root/"research"/name)
for path in (root/"masks").rglob("*"):
    if path.is_file() and path.suffix in [".json",".npz"]:
        paths.append(path)
for path in (root/"results").rglob("*"):
    if not path.is_file():
        continue
    if path.suffix in [".csv",".json",".md",".png"]:
        paths.append(path)
    elif path.suffix==".npz" and path.name.startswith(("candidates_","scored_","predictions_")):
        paths.append(path)
for name in ["precision-report.pdf","precision-report.html","project-summary.pdf","precision-font-verification.json","project-demo.mp4","demo-script.md"]:
    paths.append(root/"deliverables"/name)
for path in (root/"deliverables"/"previews").glob("precision-report-page-*.png"):
    paths.append(path)
records=[]
for source in sorted(set(paths)):
    assert source.is_file(), f"Expected publication artifact missing: {source}"
    relative=source.relative_to(root)
    destination=target/relative
    assert destination.resolve().is_relative_to(target.resolve())
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,destination)
    records.append(dict(path=relative.as_posix(),bytes=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
metadata=json.loads((root/"dataset-info.json").read_text(encoding="utf-8-sig"))
(target/"dataset-info.json").write_text(json.dumps(dict(id="gary23ai/EMSeek",sha=metadata["sha"],
    note="Minimal pinned repository metadata; full upstream metadata is not required by the audit."),indent=2))
(target/".gitignore").write_text(".venv/\n.runtime/\n__pycache__/\ndata/\ngithub-repo/\nresearch/author-archive/\nresearch/author-EMSeek.zip\nmiro-response.html\n*.log\n")
(target/".gitattributes").write_text("# Preserve exact configuration/calibration bytes and recorded SHA256 values across platforms.\n* -text\n*.pdf binary\n*.png binary\n*.mp4 binary\n*.npz binary\n")
patterns=[r"gh[pousr]_[A-Za-z0-9]{20,}",r"github_pat_[A-Za-z0-9_]{20,}",r"AKIA[0-9A-Z]{16}",r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",r"https://[^/\s:]+:[^/\s@]+@"]
scanned=0
for path in target.rglob("*"):
    if not path.is_file() or ".git" in path.relative_to(target).parts:
        continue
    assert not any(part in [".venv",".runtime","data","author-archive"] for part in path.relative_to(target).parts)
    if path.suffix in [".py",".ps1",".md",".json",".ipynb",".html",".txt",".csv"]:
        content=path.read_text(encoding="utf-8-sig")
        for pattern in patterns:
            assert re.search(pattern,content) is None, f"Potential credential pattern in {path.relative_to(target)}; inspect locally before upload."
        scanned+=1
manifest=dict(status="CURATED_FOR_USER_AUTHORIZED_PUBLIC_REPOSITORY",original_project_files=records,
    files_scanned_for_common_secret_patterns=scanned,raw_data_included=False,third_party_source_archives_included=False,
    user_visibility_choice="public",font_files_included=False,
    line_ending_policy="No Git text normalization; frozen configuration hashes bind exact bytes.",
    note="Secret-pattern scanning is a supporting check, not proof of absence. Authenticated GitHub upload is performed separately, with credentials held only in process memory.")
(target/"PUBLICATION_MANIFEST.json").write_text(json.dumps(manifest,indent=2))
(root/"publication-package.json").write_text(json.dumps(dict(path=str(target),file_count=len(records),text_files_scanned=scanned),indent=2))
print(json.dumps(dict(path=str(target),original_files=len(records),text_files_scanned=scanned,total_bytes=sum(r["bytes"] for r in records)),indent=2))
