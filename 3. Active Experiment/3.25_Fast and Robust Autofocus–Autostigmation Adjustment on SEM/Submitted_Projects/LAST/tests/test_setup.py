import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from last import setup
from last.protocol import verify_file
from last.setup import prepare_source, safe_parts, write_member


@pytest.mark.parametrize(
    "malicious",
    ["../escape", "top/../../../escape", "/rooted", "C:/rooted", "top\\escape"],
)
def test_unsafe_archive_paths_are_rejected(malicious):
    with pytest.raises(ValueError, match="Unsafe"):
        safe_parts(malicious)


def test_corrupt_asset_fails_digest_before_use(tmp_path):
    path = tmp_path / "corrupted"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file(path, "0" * 64)


def test_existing_file_is_preserved_when_extracting(tmp_path: Path):
    archive = tmp_path / "zip"
    dest = tmp_path / "existing"
    dest.write_text("original", encoding="utf-8")
    with ZipFile(archive, "x") as source:
        source.writestr("existing", "replacement")
    with ZipFile(archive) as source, pytest.raises(FileExistsError):
        write_member(source, source.getinfo("existing"), dest)
    assert dest.read_text(encoding="utf-8") == "original"


def test_repacked_source_needs_identical_members_before_extraction(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(setup, "ASSETS", tmp_path)
    (tmp_path / "source-files.json").write_text(
        json.dumps(
            {"sem_fastgym/__init__.py": hashlib.sha256(b"same bytes").hexdigest()}
        ),
        encoding="utf-8",
    )
    archive = tmp_path / "repacked.zip"
    output = tmp_path / "extracted"
    with ZipFile(archive, "x") as source:
        source.writestr("arbitrary-root/sem_fastgym/__init__.py", "same bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_source(archive, output)
    prepare_source(archive, output, allow_repacked=True)
    assert (output / "sem_fastgym/__init__.py").read_bytes() == b"same bytes"
    corrupt = tmp_path / "corrupt.zip"
    with ZipFile(corrupt, "x") as source:
        source.writestr("arbitrary-root/sem_fastgym/__init__.py", "altered")
    with pytest.raises(ValueError, match="Source member SHA-256 mismatch"):
        prepare_source(corrupt, tmp_path / "rejected", allow_repacked=True)
    assert not (tmp_path / "rejected").exists()
