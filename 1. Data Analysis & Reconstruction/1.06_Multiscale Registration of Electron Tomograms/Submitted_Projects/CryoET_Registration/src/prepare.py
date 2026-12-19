"""Stream only the G04_L15 inputs required for high-to-medium registration."""

import argparse
import hashlib
import json
import lzma
import shutil
import tarfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

MAN = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))


def verify(path, rec):
    if path.stat().st_size != rec["bytes"]:
        raise ValueError(f"Unexpected length for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != rec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def extract(archive, wanted, data):
    with ExitStack() as stack:
        source = stack.enter_context(archive.open("rb"))
        if archive.suffix == ".zst":
            import zstandard

            stream = stack.enter_context(
                zstandard.ZstdDecompressor(max_window_size=2**24).stream_reader(source)
            )
        elif archive.suffix == ".xz":
            stream = stack.enter_context(lzma.LZMAFile(source))
        else:
            raise ValueError(archive)
        tar = stack.enter_context(tarfile.open(fileobj=stream, mode="r|", bufsize=1024**2))
        for member in tar:
            if member.name not in wanted:
                continue
            rec = wanted.pop(member.name)
            if not member.isfile() or member.size != rec["bytes"]:
                raise ValueError(f"Unexpected member {member.name}")
            path = data / rec["filename"]
            with NamedTemporaryFile(dir=data, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                with tar.extractfile(member) as src, tmp_path.open("wb") as out:
                    shutil.copyfileobj(src, out, length=2**20)
                verify(tmp_path, rec)
                if path.exists():
                    verify(path, rec)
                else:
                    tmp_path.rename(path)
                print("Verified", path, flush=True)
            finally:
                tmp_path.unlink(missing_ok=True)
            if not wanted:
                return
    raise ValueError(f"Missing archive members {list(wanted)}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--archives", type=Path, required=True, help="Directory with the three Zenodo archives"
    )
    cli.add_argument("--data", type=Path, required=True, help="Output directory for verified files")
    cli.add_argument("--isonet-only", action="store_true", help="Skip the Warp tilt stack and XML")
    args = cli.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    targets = defaultdict(dict)
    for key, rec in MAN.items():
        if args.isonet_only and key in ("stack", "xml"):
            continue
        path = args.data / rec["filename"]
        if path.exists():
            verify(path, rec)
            print("Verified", path, flush=True)
        else:
            targets[args.archives / rec["archive"]][rec["member"]] = rec
    for archive, wanted in targets.items():
        print("Reading", archive, flush=True)
        extract(archive, wanted, args.data)


if __name__ == "__main__":
    main()
