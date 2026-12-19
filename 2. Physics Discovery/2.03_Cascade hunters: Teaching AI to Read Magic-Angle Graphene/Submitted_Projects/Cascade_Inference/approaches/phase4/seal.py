"""Commit to all results, referencing each private product without disclosing the key."""
import argparse
import hashlib
import json

from .ledger import HERE, checked, git, load, plain, revision, save, sha

FREEZE = HERE / "freeze.json"


def unordered_digest(profiles, canonical):
    """Independent of fresh assignment and transport permutations, preserving each pairing."""
    if not profiles or set(profiles) != set(canonical):
        raise ValueError("Missing results")
    packed = sorted(json.dumps([profiles[i], canonical[i]], sort_keys=True, allow_nan=False,
                               separators=(",", ":")) for i in profiles)
    return hashlib.sha256("\n".join(packed).encode()).hexdigest()


def manifest(uid):
    folder, record = checked(uid, "fit")
    prep, prior = checked(record["previous"], "prepare")
    if sha(prep / "record.json") != record["preparation_sha256"]:
        raise ValueError("Changed preparation")
    if record["n"] != 4 or prior["n"] != 4:
        raise ValueError("Incomplete experiment")
    profiles = load(folder / "profiles.json")
    canonical = load(folder / "canonical.json")
    if set(profiles) != set(map(str, range(4))):
        raise ValueError("Incomplete profile roster")
    return dict(frozen=True, scope="Phase 4 real STM only", id=uid, n=record["n"],
                revision=record["revision"], dataset=record["dataset"], lock=record["lock"],
                plans=record["plans"], prepared=record["previous"],
                preparation_sha256=record["preparation_sha256"],
                fit_record_sha256=sha(folder / "record.json"), outputs=record["outputs"],
                paired_sha256=unordered_digest(profiles, canonical),
                exclusions=record["excluded"], artifact=record["configs"]["a4/direct"]["files"])


def verified():
    """A tracked, unchanged freeze is mandatory before disclosure."""
    sealed = load(FREEZE)
    committed = git("show", f"HEAD:{FREEZE}")
    if json.loads(committed) != sealed or manifest(sealed["id"]) != sealed:
        raise ValueError("Uncommitted or invalid freeze")
    return sealed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("uid")
    uid = parser.parse_args().uid
    current = revision()
    sealed = manifest(uid)
    if current != sealed["revision"]:
        raise RuntimeError("Seal at the clean fit revision")
    save(plain(FREEZE), sealed)
    print("Sealed", sealed["n"], "profiles and canonical decisions", sealed["paired_sha256"])


if __name__ == "__main__":
    main()
