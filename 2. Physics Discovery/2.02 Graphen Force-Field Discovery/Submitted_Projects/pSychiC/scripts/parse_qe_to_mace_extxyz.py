"""Parse converged Quantum ESPRESSO outputs into MACE-ready REF_energy / REF_forces extxyz."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.io import read as ase_read, write as ase_write

QE_DIR = Path(__file__).resolve().parent


def is_qe_converged(out_path: Path) -> bool:
    txt = out_path.read_text(encoding="utf-8", errors="ignore")
    return ("JOB DONE." in txt) and ("convergence has been achieved" in txt)


def main() -> None:
    meta = json.loads((QE_DIR / "metadata.json").read_text(encoding="utf-8"))
    out_dir = QE_DIR / "outputs"

    e0s: dict[int, float] = {}
    configs = []
    skipped = []

    for entry in meta:
        name = entry["job_name"]
        out_path = out_dir / f"{name}.out"
        if not out_path.exists():
            skipped.append((name, "missing .out"))
            continue
        if not is_qe_converged(out_path):
            skipped.append((name, "not converged"))
            continue

        at = ase_read(out_path, format="espresso-out")
        energy = float(at.get_potential_energy())
        forces = np.asarray(at.get_forces(), dtype=np.float64)

        if entry["isolated_atom"]:
            z = int(at.get_atomic_numbers()[0])
            e0s[z] = energy
            print(f"Isolated atom E0[Z={z}] = {energy:.6f} eV ({name})")
            continue

        at_clean = at.copy()
        at_clean.calc = None
        at_clean.info["REF_energy"] = energy
        at_clean.info["motif"] = entry["motif"]
        at_clean.info["dft_source"] = "QE_PBE_D3_PAW"
        at_clean.arrays["REF_forces"] = forces
        configs.append(at_clean)

    print(f"Parsed {len(configs)} converged DFT slab configs | Skipped {len(skipped)}: {skipped}")
    if e0s:
        print(f"Use in MACE config -> E0s: \"{e0s}\"")

    if len(configs) == 0:
        raise SystemExit("No converged QE slab outputs found yet.")

    rng = np.random.default_rng(42)
    idx = np.arange(len(configs))
    rng.shuffle(idx)
    n_val = max(2, int(round(0.20 * len(configs))))
    val_cfgs = [configs[i] for i in idx[:n_val]]
    trn_cfgs = [configs[i] for i in idx[n_val:]]

    ase_write(QE_DIR / "dft_train_si_graphene.extxyz", trn_cfgs)
    ase_write(QE_DIR / "dft_val_si_graphene.extxyz", val_cfgs)
    print(f"Saved {len(trn_cfgs)} train -> qe_roar_dft/dft_train_si_graphene.extxyz")
    print(f"Saved {len(val_cfgs)} val   -> qe_roar_dft/dft_val_si_graphene.extxyz")


if __name__ == "__main__":
    main()
