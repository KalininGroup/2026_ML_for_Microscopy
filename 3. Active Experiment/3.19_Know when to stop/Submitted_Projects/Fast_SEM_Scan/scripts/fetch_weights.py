"""Download the trained models from GitHub and put them where src/ours expects them.

    python scripts/fetch_weights.py                      # all nine models (840 MiB)
    python scripts/fetch_weights.py --fold outer_AsCast  # the three models of one held-out specimen (280 MiB)
    python scripts/fetch_weights.py --check              # only check what is on disk; download nothing

weights_manifest.json (repository root) lists, for each model, its download address (url), file name, fold,
seed, size, SHA-256 and target path (runs/<fold>/seed<k>/final.pt, the path ours.measure and ours.loop
read with their default --runs). An entry without a url is taken from the GitHub release named by
"repository" and "tag".

- A model already at its target with the right size and SHA-256 is skipped.
- A download is written to <target>.part and moved to the target only after its size and SHA-256
  match the manifest. An interrupted download is resumed from the .part file (on the next attempt,
  or on the next run), if the server allows it; otherwise it starts again. A .part file that turns
  out wrong is deleted and the model downloaded again from the start.
- A file at the target with other contents (your own training, say) is never overwritten, unless
  --force is given.
- If a file is not there, the script says so and changes nothing.

Standard library only. Exit code 0 when every requested model is in place and correct, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "weights_manifest.json"
GITHUB = "https://github.com"
GITHUB_API = "https://api.github.com"
USER_AGENT = "michack3-reliable-sem-fetch-weights/1.0"
CHUNK = 1 << 20
TIMEOUT_S = 60
ATTEMPTS = 3  # per model: an interrupted download is resumed up to twice before giving up
RETRY_PAUSE_S = 2  # times the attempt number
SPARE_BYTES = 200 * 2**20  # free disk space left over after the downloads


class FetchError(Exception):
    """A model could not be fetched; the message says why and what to do."""


class NotFound(FetchError):
    """The server answered 404 for a model's URL."""


class WrongFile(FetchError):
    """The server offers another file than the manifest describes (size); retrying will not help."""


def mib(n: int) -> str:
    return f"{n / 2**20:.1f} MiB"


def load_manifest(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FetchError(f"{path} not found; run this script from a clone of the repository") from None
    for key in ("repository", "tag", "files"):
        if key not in doc:
            raise FetchError(f"{path}: no '{key}' entry")
    return doc


def release_base(doc: dict, base_url: str | None) -> str:
    if base_url:
        return base_url.rstrip("/")
    return f"{GITHUB}/{doc['repository']}/releases/download/{doc['tag']}"


def target_of(entry: dict, runs: Path | None) -> Path:
    rel = Path(entry["target"])
    if runs is None:
        return REPO_ROOT / rel
    return Path(runs) / rel.relative_to(rel.parts[0])  # runs/<fold>/seed<k>/final.pt -> <runs>/<fold>/...


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def matches(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"] and sha256_of(path) == entry["sha256"]


def shown(path: Path) -> str:
    """A path as printed: relative to the repository root when inside it."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def select(doc: dict, folds) -> list[dict]:
    known = sorted({e["fold"] for e in doc["files"]})
    if not folds:
        return list(doc["files"])
    unknown = [f for f in folds if f not in known]
    if unknown:
        raise SystemExit(f"--fold {' '.join(unknown)}: not in the manifest; folds: {', '.join(known)}")
    return [e for e in doc["files"] if e["fold"] in folds]


def explain_404(doc: dict, name: str, url: str, custom_base: bool) -> str:
    """Why a model's URL gave 404: no release with this tag yet, or the release lacks this file."""
    if custom_base:
        return f"{url} was not found (HTTP 404)."
    repo, tag = doc["repository"], doc["tag"]
    api = f"{GITHUB_API}/repos/{repo}/releases/tags/{tag}"
    try:
        req = urllib.request.Request(api, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            assets = [a.get("name") for a in json.load(resp).get("assets", [])]
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return (f"There is no release with the tag {tag} in github.com/{repo} yet, so the trained models "
                    "have not been published. Once the release is up, run this again.")
        return f"{url} was not found (HTTP 404), and the release could not be checked (HTTP {err.code} from {api})."
    except (urllib.error.URLError, OSError, ValueError):
        return f"{url} was not found (HTTP 404), and the release could not be checked."
    listed = ", ".join(assets) if assets else "no files"
    return (f"The release {tag} of github.com/{repo} exists but has no file named {name} (it has: {listed}). "
            "The file names must be exactly those in weights_manifest.json.")


def open_url(url: str, start: int):
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S)


def download_part(url: str, part: Path, size: int, say) -> None:
    """Bring part up to size bytes, resuming from its current length when the server allows ranges.
    Raises NotFound on 404 and FetchError if the transfer stops early (part is kept for a resume)."""
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        return
    try:
        resp = open_url(url, have)
    except urllib.error.HTTPError as err:
        if err.code == 416 and have:  # the server cannot resume from here: start again
            say("cannot resume; starting again")
            part.unlink()
            return download_part(url, part, size, say)
        if err.code == 404:
            raise NotFound(url) from None
        raise FetchError(f"HTTP {err.code} {err.reason} from {url}") from None
    except (urllib.error.URLError, OSError) as err:
        raise FetchError(f"could not reach {url} ({getattr(err, 'reason', err)})") from None
    with resp:
        mode = "wb"
        if have and resp.status == 206:
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", resp.headers.get("Content-Range", "").strip())
            if m and int(m[1]) == have and (m[3] == "*" or int(m[3]) == size):
                mode = "ab"
                say(f"resuming at {mib(have)}")
            else:
                resp.close()
                say("unexpected answer to a resume; starting again")
                part.unlink()
                return download_part(url, part, size, say)
        elif resp.status == 200:
            if have:
                say("the server does not resume downloads; starting again")
            have = 0
        else:
            raise FetchError(f"HTTP {resp.status} from {url}")
        length = resp.headers.get("Content-Length")
        if length is not None and have + int(length) != size:
            raise WrongFile(f"{url} offers {have + int(length)} bytes, but weights_manifest.json expects {size}: "
                            "the file in the release is not the trained model the manifest describes")
        part.parent.mkdir(parents=True, exist_ok=True)
        marks = [(25 * q, size * q // 4) for q in (1, 2, 3) if size * q // 4 > have]  # progress at 25/50/75 %
        try:
            with part.open(mode) as f:
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    f.write(block)
                    have += len(block)
                    if have > size:
                        raise WrongFile(f"{url} sent more than the {size} bytes weights_manifest.json expects")
                    while marks and have >= marks[0][1]:
                        say(f"{marks.pop(0)[0]} %")
        except (http.client.HTTPException, OSError) as err:
            raise FetchError(f"the download stopped after {mib(have)} of {mib(size)} ({err})") from None
    if have < size:
        raise FetchError(f"the download stopped after {mib(have)} of {mib(size)}")


def fetch_one(entry: dict, url: str, target: Path, say) -> None:
    """Download one model to target.part, check it, move it to target."""
    part = target.with_name(target.name + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        resumed = part.is_file() and part.stat().st_size > 0
        try:
            download_part(url, part, entry["size"], say)
        except NotFound:
            raise
        except WrongFile:
            part.unlink(missing_ok=True)
            raise
        except FetchError as err:
            if attempt == ATTEMPTS:
                raise FetchError(f"{err}. The part already downloaded is kept in {shown(part)}; run this again "
                                 "to resume.") from None
            say(f"{err}; trying again in {RETRY_PAUSE_S * attempt} s")
            time.sleep(RETRY_PAUSE_S * attempt)
            continue
        if sha256_of(part) == entry["sha256"]:
            os.replace(part, target)
            return
        part.unlink()
        if not resumed or attempt == ATTEMPTS:
            raise FetchError(f"{url} has another SHA-256 than weights_manifest.json: the file in the release is not "
                             "the trained model the manifest describes. Nothing was put in place.")
        say("the resumed file did not check out; downloading it again from the start")
    raise FetchError(f"could not fetch {url}")


def check_space(todo: list, folder: Path) -> None:
    need = sum(e["size"] - (p.stat().st_size if p.is_file() else 0) for e, _, p in todo)
    probe = folder
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if need + SPARE_BYTES > free:
        raise FetchError(f"not enough disk space: the download needs {mib(need)} and {mib(free)} is free "
                         f"(keeping {mib(SPARE_BYTES)} spare)")


def run(argv=None, say=None) -> int:
    ap = argparse.ArgumentParser(prog="python scripts/fetch_weights.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--fold", nargs="+", metavar="FOLD",
                    help="only the models of these folds, e.g. outer_AsCast (default: all nine)")
    ap.add_argument("--check", action="store_true", help="check the models on disk; download nothing")
    ap.add_argument("--force", action="store_true", help="replace a file at a target that has other contents")
    ap.add_argument("--runs", type=Path, default=None,
                    help="put the models in RUNS/<fold>/seed<k>/final.pt instead of the repository's runs/")
    ap.add_argument("--manifest", type=Path, default=MANIFEST, help=argparse.SUPPRESS)
    ap.add_argument("--base-url", default=None,
                    help="download from this address instead (a mirror; tests)")
    a = ap.parse_args(argv)

    def _say(text="", end="\n"):
        print(text, end=end, flush=True)

    say = say or _say
    try:
        doc = load_manifest(a.manifest)
        entries = select(doc, a.fold)
        base = release_base(doc, a.base_url)
        # an entry's own url wins; --base-url (a mirror, tests) overrides both
        plan = [(e, e["url"] if e.get("url") and not a.base_url else f"{base}/{e['name']}", target_of(e, a.runs))
                for e in entries]
        say(f"models: {doc['tag']} of github.com/{doc['repository']}" if not a.base_url else
            f"models: {base}")
        todo, wrong = [], []
        for e, url, target in plan:
            label = f"{e['name']:28s} -> {shown(target)}"
            part = target.with_name(target.name + ".part")
            if matches(target, e):
                if part.is_file():
                    part.unlink()  # left over from an earlier download; the model is in place
                say(f"{label}: in place, SHA-256 checked")
            elif target.exists() and not a.force:
                wrong.append(target)
                say(f"{label}: a different file is there; left alone (--force replaces it)")
            else:
                todo.append((e, url, target))
                note =f", {mib(part.stat().st_size)} already downloaded" if part.is_file() else ""
                say(f"{label}: {'missing' if not target.exists() else 'will be replaced'} ({mib(e['size'])}{note})")
        if a.check:
            ok = not todo and not wrong
            say("all requested models are in place" if ok else
                f"{len(todo) + len(wrong)} of {len(plan)} models not in place (run without --check to download)")
            return 0 if ok else 1
        if todo:
            check_space([(e, u, t.with_name(t.name + ".part")) for e, u, t in todo], todo[0][2].parent)
        for i, (e, url, target) in enumerate(todo, 1):
            t0 = time.perf_counter()
            say(f"[{i}/{len(todo)}] {e['name']} ({mib(e['size'])}): ", end="")
            try:
                fetch_one(e, url, target, lambda text, end=" ": say(text, end=end))
            except NotFound:
                say("")
                done = f" The {i - 1} model(s) fetched before it are in place." if i > 1 else " Nothing was changed."
                raise FetchError(explain_404(doc, e["name"], url, bool(a.base_url or e.get("url"))) + done) from None
            except FetchError:
                say("")
                raise
            dt = time.perf_counter() - t0
            say(f"done in {dt:.0f} s, SHA-256 checked -> {shown(target)}")
        if wrong:
            say(f"{len(wrong)} target(s) hold a different file and were left alone: "
                + ", ".join(shown(p) for p in wrong) + " (run with --force to replace them)")
            return 1
        say(f"{len(plan)} model(s) in place" + (f" ({len(todo)} downloaded)" if todo else ""))
        return 0
    except FetchError as err:
        say(f"error: {err}")
        return 1
    except KeyboardInterrupt:
        say("")
        say("stopped; a partly downloaded model is kept as <target>.part and resumed on the next run")
        return 1


def main(argv=None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
