# Amendment 2 · GPU renders, seed tolerance, configurations per block

16 December 2026, 14:30 CET · Written before any Ti-only or O-only thermal scene exists

Thermal renders on disk at this point: the null and the whole-column ±10 pm control, at the locked primary amplitudes.

## Device

Rohit asked for the GPU and approved the download. `render118.py` gained an optional switch and no longer matches its Amendment 1 hash. The physical settings are unchanged. The full account is in [NOTES.md](NOTES.md).

- Pixel level: static null and Ti +10 pm match the CPU renders within 5.5 × 10⁻⁷ at all eight thicknesses.
- Gain level: all 15 static scenes were re-rendered on the GPU into `static-gpu/`. Every gain at every thickness matches the CPU value within 0.00001. The 3.1 nm planes match the archived scenes within 1.2 × 10⁻⁷.

All thermal renders are GPU renders. Static results quoted in reports stay the CPU ones.

## Seed criterion

The pre-registration says one scene rendered twice with seed 118001 must be identical. Restated: the thermal displacements must be bit-identical, and the images must agree within 10⁻⁶.

- Displacements drawn twice with seed 118001 are bit-identical. The +10 and −10 pm scenes receive the same displacements within 10⁻¹⁵ Å.
- The null scene rendered twice on the GPU agrees within 4.5 × 10⁻⁸.

## Stage 0 result and choice

Whole-column control at four configurations per block, mean and block standard error by thickness, 3.1 to 25.0 nm:

| | 3.1 | 6.2 | 9.4 | 12.5 | 15.6 | 18.7 | 21.9 | 25.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gain | 1.002 | 1.007 | 1.009 | 1.011 | 0.997 | 0.999 | 0.994 | 0.992 |
| SE | 0.002 | 0.003 | 0.002 | 0.001 | 0.000 | 0.001 | 0.002 | 0.001 |

The rule asks for a standard error of 0.03 or less at 3.1 and 12.5 nm. Four configurations meet it, so **the primary analysis uses four per block**. The null reads about 1 pm in the mean with a block spread of 2 to 3 pm, and all 16 sites are found. Shared seeds cancel that scatter in the pair.

A rigid column shift is the easiest case for this cancellation. A Ti-only shift may be noisier. So every scene is also rendered at eight per block. Gate V3 uses that comparison as written, and the eight-per-block gains are reported beside the primary ones. This is fixed here, before any Ti-only number exists.

## Box-size gate

`render118.py` takes a 5×5 box with 320 grid points and scans the central cell. V4 runs on the null, the whole-column pair and the Ti-only ±10 pm pair, static and thermal.

## Unchanged

Amplitudes, matrix, seeds, readout, gates V1 to V4 and rules T2 to T4.
