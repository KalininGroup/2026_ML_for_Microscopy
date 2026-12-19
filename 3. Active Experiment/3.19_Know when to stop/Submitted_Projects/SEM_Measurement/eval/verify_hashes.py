"""Check the sha256 hashes pre-registered in eval/PREREG_domain_shift.md §7-§8 against the files
in the commits named there (PREREG §11).

The hashes were computed on Windows, on the bytes on disk at the time. With core.autocrlf=true some
files were on disk with CRLF line endings (checked out by git) and others still with LF (just written),
so each hash matches one of the two forms. This script reads each file from the named commit and
accepts either form, reporting which one matched.

Usage: python eval/verify_hashes.py   (needs git on PATH; run from anywhere inside the repo)
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (section, commit, path, sha256 as written in the pre-registration)
FROZEN = [
    ("S7", "a8ea68c", "agent/agent.py", "42fd8002a4137149e4fa71905335f2d936946134348bc24510a82c654e8f6852"),
    ("S7", "a8ea68c", "agent/context.py", "2335c65e004598e3f93ad6e5d437c9a69cbe3cd8bd47039b138d9888177488cb"),
    ("S7", "a8ea68c", "agent/literature_cache.json", "748b86d7f293be7001b6c9de09783a6d84aa43bde8c0d1e34aed2955d8f59499"),
    ("S7", "a8ea68c", "eval/run_agent.py", "aeed25088ffdfad90253ddfc7a8c3023917bc0df48a3bcb01e60d5cd5de8cd8b"),
    ("S8.6", "674ec1b", "eval/round2/design_policy.py", "30fe831ad79f22eaf1470deaf40dd5553253f01368f059a7d6686f5c01343c2e"),
    ("S8.6", "674ec1b", "eval/round2/sandbox_runner.py", "9fc08a1a34bda6518c2940e49aac51722e78b215694ef83344ec7bd958224a19"),
    ("S8.6", "674ec1b", "eval/round2/eval_round2.py", "2b37e5534e27a1d7b8da3e0abe9ad4f3f309cd2776328088cce2969dfcef4530"),
    ("S8.6", "674ec1b", "eval/ds_manifest.py", "ad1c19f96fbfea92f33b163ef6967b32861ec69f5dfc65e053b8797d6c63ce8b"),
    ("S8.6", "674ec1b", "eval/run_agent.py", "52e504e5afbb78e587d4a6f851580eecfbd3fd97cc756e2d6137bd2852d01502"),
    ("S8.6", "674ec1b", "results/domain_shift/manifest.json", "aafa0895ea5031cb220b34168fbd57c83c620d1a6c1dd91f7a55b12cc18c5d05"),
    ("S8.6", "674ec1b", "agent/agent.py", "42fd8002a4137149e4fa71905335f2d936946134348bc24510a82c654e8f6852"),
    ("S8.6", "674ec1b", "agent/context.py", "2335c65e004598e3f93ad6e5d437c9a69cbe3cd8bd47039b138d9888177488cb"),
    ("S8.6", "674ec1b", "agent/literature_cache.json", "748b86d7f293be7001b6c9de09783a6d84aa43bde8c0d1e34aed2955d8f59499"),
    ("S8.7", "881f3f8", "eval/round2/design_policy.py", "338abaa8f941da17f37c8075d1d92bfc834fa8c1290db24472d3abe5a5bf4cce"),
]


def blob(commit: str, path: str) -> bytes:
    # git stores LF (autocrlf=true); `git show` returns the stored bytes
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def main() -> int:
    ok = True
    for sec, commit, path, want in FROZEN:
        data = blob(commit, path)
        lf = data.replace(b"\r\n", b"\n")
        forms = {"LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
        match = [k for k, b in forms.items() if hashlib.sha256(b).hexdigest() == want]
        ok &= bool(match)
        print(f"{'OK ' if match else 'BAD'} {sec:5s} {commit} {path:38s} {match[0] if match else 'no match'}")
    print("all pre-registered hashes match" if ok else "SOME HASHES DO NOT MATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
