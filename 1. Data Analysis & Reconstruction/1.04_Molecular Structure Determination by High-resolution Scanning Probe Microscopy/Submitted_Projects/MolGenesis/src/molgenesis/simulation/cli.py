import os
import sys
import argparse
from pathlib import Path

DEFAULT_MOLECULES = [
    ("TOAT_Cl_2Br", "N(c1c(O2)cc(Cl)cc1O3)(c1c2cc(Br)cc1O4)c1c3cc(Br)cc14"),
    ("TOAT", "N(c1c(O2)cccc1O3)(c1c2cccc1O4)c1c3cccc14"),
    ("H2Pc", "N1C2=C3C=CC=CC3=C1N=C4N=C(N=C5NC(=NC6=NC(=N2)C7=CC=CC=C76)C8=CC=CC=C85)C9=CC=CC=C94"),
    ("PTCDA", "C1=CC2=C3C(=CC=C4C3=C1C5=C6C4=CC=C7C6=C(C=C5)C(=O)OC7=O)C(=O)OC2=O"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="MolGenesis HR-AFM Synthetic Dataset Generator")
    parser.add_argument("--input", "-i", type=str, default=None, help="Input CSV with columns 'id' and 'smiles'")
    parser.add_argument("--output", "-o", type=str, default="data/dataset_hrafm", help="Output dataset directory")
    parser.add_argument("--preset", type=str, default="default", choices=["default", "large", "fast", "ai_3d"], help="Physics/grid preset")
    parser.add_argument("--workers", "-w", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--omp-threads", type=int, default=None, help="OpenMP threads per worker (auto-balanced if omitted)")
    parser.add_argument("--variants", "-v", type=int, default=1, help="Random orientations/tilts per molecule")
    parser.add_argument("--preview", type=int, default=4, help="Number of preview PNG panels to render")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to read from CSV")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.variants < 1:
        parser.error("--variants must be at least 1")
    omp = args.omp_threads if args.omp_threads is not None else max(1, (os.cpu_count() or 8) // args.workers)
    if omp < 1:
        parser.error("--omp-threads must be at least 1")
    os.environ["OMP_NUM_THREADS"] = str(omp)
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    from molgenesis.simulation.config import SimulationConfig
    from molgenesis.simulation.pipeline import load_molecules_csv, run_batch_generation

    cfg = SimulationConfig.from_preset(args.preset)
    molecules = load_molecules_csv(Path(args.input), limit=args.limit) if args.input else DEFAULT_MOLECULES

    run_batch_generation(
        molecules=molecules,
        output_dir=Path(args.output),
        cfg=cfg,
        workers=args.workers,
        variants=args.variants,
        preview_count=args.preview,
        base_seed=args.seed,
    )


if __name__ == "__main__":
    main()
