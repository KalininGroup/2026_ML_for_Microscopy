"""Check group separation and file integrity using opaque local tokens only."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as b
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emseek"))
import mask_check


def require_rejection(action):
    try:
        action()
    except (ValueError, OSError):
        return
    raise AssertionError("Invalid input was accepted")


def run(folder):
    fields = folder / "fields.csv"
    header = ",".join(b.HEADER) + "\n"

    def inspect(*rows):
        fields.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
        return b.parse_manifest(fields)

    # Related fields may share one evaluation group. Development data are not opened.
    rows, counts, token = inspect(
        "1,trainA,train,,", "2,sessionA,evaluation,a.npy,a.txt",
        "3,sessionA,evaluation,b.npy,b.txt",
    )
    assert len(rows) == counts["evaluation"] == 2
    assert rows[0]["group"] == rows[1]["group"] == "sessionA"
    assert token == b.digest(fields.read_bytes())
    for invalid in ("2,G,train,,", "2,g,evaluation,b,r", "2,G,evaluation,b,./r",
                    "2,h,evaluation,r,b", "2,h,evaluation,a,t"):
        require_rejection(lambda: inspect("1,G,evaluation,a,r", invalid))
    require_rejection(lambda: inspect("1,G,evaluation,x,x"))

    # Do not need a detector, a snapshot, or any actual image or label.
    member = folder / "token"
    member.write_bytes(b"fixed")
    assert b.read_unchanged(member, Path.read_bytes) == b"fixed"

    def change(path):
        previous = path.read_bytes()
        path.write_bytes(b"changed")
        return previous

    require_rejection(lambda: b.read_unchanged(member, change))
    require_rejection(lambda: b.read_unchanged(folder / "missing", Path.read_bytes))
    for code, percent in zip((4, 6, 7, 8, 10), ("10", "15", "17.5", "20", "25")):
        check = mask_check.addresses(code, [24081507, 1, 0, code])
        assert check.tobytes() == b.compare.prescribed(percent, 1).tobytes()
    print("PASS grouped manifests, split isolation, file checks and all five masks.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
