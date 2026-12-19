"""Regenerate reviewed outputs from private records. Does not run any inference."""
import argparse
from pathlib import Path

from .evidence import CONFIG, read_evidence
from .figures import render
from .ledger import job, load, plain, save, sha
from .tables import private_tables, public_tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare against committed exports")
    args = parser.parse_args()
    cfg = load(CONFIG)
    prior = [r["id"] for r in cfg["records"]]
    with job("review", "Verified summaries and local figures, no fits", seeds="none",
             config_sha256=sha(CONFIG), previous=prior) as (folder, record):
        comparison, controls, qmc, paired, provenance = read_evidence(cfg)
        record["n"] = len(comparison["panels"])
        save(folder / "provenance.json", provenance)
        with (folder / "alternatives.md").open("x") as file:
            file.write(private_tables(comparison["panels"]))
        with (folder / "tables.md").open("x") as file:
            file.write(public_tables(comparison, controls, qmc, paired))
        render(folder, comparison, controls, qmc)
        for name in cfg["outputs"]:
            p = plain(folder / name)
            if Path(name).name != name or not 0 < p.stat().st_size < (1 << 20):
                raise ValueError("Bad export")
            if args.check:
                parent = "figures" if name.endswith(".png") else "results"
                path = plain(Path(parent) / "curated/phase4" / name)
                if sha(path) != sha(p):
                    raise ValueError("Curated export differs from fresh output")
            print(name, p.stat().st_size, sha(p))


if __name__ == "__main__":
    main()
