# 1.1 · Recover the aspirin structure

On the same 275 images, intensity agreement recovered all 13 non-hydrogen atoms in 5/16 starts in setting a and 9/16 in c. Geometry recovered zero. When each method selected frames independently, CrystFEL also reached 9/16 in c. The pooled geometry solver inferred P2₁/m.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.1 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Bash and GNU coreutils on Linux. Use a separate conda-forge environment with Python 3.12.16, cctbx-base 2026.11, NumPy 2.5.5, SciPy 1.18.1, RDKit 2026.09.3 and Pillow 13.0.0. Point ASPIRIN_RAW at all 664 original organizer TIFFs in one directory. Keep the reference CIF apart. The solver runs blind.

```sh
ASPIRIN_RAW=/absolute/path/to/tiffs bash replay.sh "$PWD/solution" 2
(cd solution && sha256sum -c SHA256SUMS)
```

The runner finds spots, indexes 507 frames, integrates intensities, resolves the axis ambiguity, merges 275 frames, then solves both settings with 16 starts each. Look for 1,329 unique reflections. Expected SHA-256 for the two tables under `solution/export/` follows.

| File | SHA-256 |
|---|---|
| reflections_hkl.csv | `497cf3cf03a52d94d289b74a9082c082cce4464c25e373a739a0080f761bc04d` |
| reflections_hkl_alternate_ac_exchanged.csv | `717880005c6ac94e53f78f7ea0e3440b42c829e58be86b52f7dd35a65cd839a8` |

The blind solver's internal counts of 6 and 10 describe candidate solutions. The paper requires all 13 elements matched within 0.5 Å after comparison with the reference. Its 5 and 9 come from the separate per-seed study.

### Compare three assignments

Use CrystFEL 0.12.0 ambigator at revision `696b49fe199376bbb9e94408112fd6dc8f600d83`. Run after the raw pipeline. Only use the integration pickle from your own run.

```sh
AMBIGATOR=/absolute/path/to/ambigator NPROC=2 bash compare.sh solution /absolute/path/to/reference.cif comparison-output
```

The driver compares all three methods on both the common frames and their own selections. It checks intensity agreement against the pipeline export, solves each distinct table with seeds 1 through 16 and freezes models before using the reference. It checks the paired decisions against [evidence.csv](evidence.csv). Inspect `comparison-output/comparison.csv` for space groups and elemental agreement and `paired_by_setting.csv` for all 64 rows.

## Verification scope

Starting at the trusted integration output reproduced both reflection tables and all six model CIFs byte for byte. The three-way comparison solved 10 distinct tables with 16 seeds per table, reusing identical tables across the two populations. All 64 paired rows matched the original export byte for byte.
