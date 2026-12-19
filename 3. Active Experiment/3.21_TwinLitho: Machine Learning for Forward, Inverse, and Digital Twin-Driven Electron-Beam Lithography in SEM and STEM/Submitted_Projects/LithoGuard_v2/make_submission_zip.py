"""Build a clean submission ZIP (allowlist-based). Excludes the virtual environment,
caches, local settings and any file that looks like it holds credentials; scans every
included text file for credential patterns and aborts if one is found."""
import hashlib, re, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT.parent / "LithoGuard_v2_submission.zip"
PREFIX = "LithoGuard_v2/"
INCLUDE_GLOBS = ["*.py", "*.md", "*.txt", "*.pdf", "*.html", "LICENSE", "claude_run.json", "offline_test.json",
                 "results/**/*", "results_v2/**/*"]
EXCLUDE_PARTS = {".venv", "__pycache__", ".git", ".claude", "outputs_v1", ".idea", ".vscode"}
EXCLUDE_NAMES = re.compile(r"(^\.env)|(credential)|(secret)|(\.key$)|(\.pem$)|(settings\.local\.json$)", re.I)
SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}|ANTHROPIC_API_KEY\s*=\s*['\"]?[A-Za-z0-9]|x-api-key\s*:\s*\S{8,}|"
                    r"Bearer\s+[A-Za-z0-9._\-]{20,}", re.I)


def files():
    seen = set()
    for g in INCLUDE_GLOBS:
        for p in sorted(ROOT.glob(g)):
            rel = p.relative_to(ROOT)
            if p.is_file() and not (set(rel.parts) & EXCLUDE_PARTS) and not EXCLUDE_NAMES.search(p.name) and rel not in seen:
                seen.add(rel); yield p, rel


def main():
    manifest, problems = [], []
    entries = list(files())
    for p, rel in entries:
        data = p.read_bytes()
        if p.suffix.lower() in {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".html", ""}:
            m = SECRET.search(data.decode("utf-8", "replace"))
            # The scanner's own pattern source is the only allowed self-match.
            if m and rel.name != "make_submission_zip.py":
                problems.append(f"{rel}: {m.group(0)[:12]}...")
        manifest.append(f"{hashlib.sha256(data).hexdigest()}  {rel.as_posix()}")
    if problems:
        sys.exit("ABORT - possible credentials:\n" + "\n".join(problems))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p, rel in entries:
            z.write(p, PREFIX + rel.as_posix())
        z.writestr(PREFIX + "MANIFEST.sha256", "\n".join(manifest) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, {len(entries)} files + MANIFEST.sha256); secret scan clean")


if __name__ == "__main__":
    main()
