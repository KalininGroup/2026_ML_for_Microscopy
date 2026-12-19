# 3.17 · Recorded-result replay (synthetic 3D AFM wall counterexample)

**Scope:** **Simulation-only** recorded results from two separate synthetic runs; all private Nanosurf real wall cloud files and real-cloud measurements (`317real` real data) are excluded pending Nanosurf permission.
1. **Six-shape synthetic development sweep (`dev_wall_records.csv`, `660` rows):** `6` wall geometries (`undercut`, `scalloped`, `stepped`, `strong_roughness`, `curved`, `pit_bump`) × `10` instances each (deterministic seeds `17000–17059`) × `11` method labels, `8` moves per instance on a `48 × 48` grid.
2. **Separate synthetic closed-loop block visibility demo (`synthetic_block_loop.csv`, `9` steps):** One known synthetic block with a point-like probe (`0.8 nm` noise), tracking unseen wall fraction across steps `0–8`.

**Key results and preserved negatives (walls):**
- **Envelope prototype killed in development — no uniformly better wall rule:**
  - **Undercut:** `envelope` degrades reconstruction error to **`95.515 nm`** vs **`52.979 nm`** for `largest_gap` (`+42.536 nm` worse; `raster` `73.102 nm`, `random` `59.779 nm`) while reducing coarse proxy flags (`0` vs `30`).
  - **Stepped:** `envelope` is worse (**`57.334 nm`** vs **`52.681 nm`** for `largest_gap`; `raster` `47.503 nm`, `random` `45.097 nm`) at **equal `0` vs `0` proxy flags**.
  - **Curved:** `envelope` is worse (`43.087 nm`, `0` flags vs `largest_gap` `33.187 nm`, `30` flags).
  - **Scalloped:** `envelope` improves both (`106.534 nm`, `2` flags vs `largest_gap` `113.211 nm`, `49` flags), and also slightly improves `strong_roughness` (`25.194` vs `26.006 nm`, `0` vs `34` flags) and `pit_bump` (`19.640` vs `21.036 nm`, `0` vs `10` flags).
- **Incomplete development benchmark:** `envelope`, `nav3d_safe`, and `uncertainty_only` produce identical scores on `5/6` wall shapes (all except `scalloped`), and all five `*_margin` baseline labels are identical to their unmargined counterparts across all `6` shapes. Posterior calibration, full tip-shank collision geometry, and sensor imperfections are absent; the proxy flag count is a coarse sampled-line check (`0` flags cannot certify physical clearance). No held-out final test was run.
- **Synthetic block loop:** Unseen fraction reaches `0` at step `4` on the cutout wall (starting `0.099375`) and step `8` on the hidden `-y` wall (starting `1.0`). Visibility coverage in one synthetic block gives no error, collision, registration, or instrument navigation guarantee.

## Offline check (no external data or third-party packages)

Requires Python 3.10+ (standard library only). Works from any working directory, including under `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

`replay.py` verifies the SHA-256 digests of `dev_wall_records.csv` (`660` rows) and `synthetic_block_loop.csv` (`9` rows), recalculates all per-wall-type RMSEs and proxy collision sums, verifies the undercut/stepped/curved degradation and shared-behavior limitations, checks the monotone visibility decay on the synthetic block, and prints `PASS 3.17 ...`.

## Deeper synthetic rerun

No private Nanosurf files are required for the synthetic development sweep. In an isolated copy of the `317` synthetic codebase outside Git, with Python 3.12+ and `numpy`:

```sh
python3 run_all.py --dev
```

(Do **not** invoke `--final-once` as a benchmark claim; the development prototype failed its premise and the final comparison protocol was intentionally not executed.)

For the repo's separate synthetic smoke example, run from the repository root:

```sh
python3 -B shared/nanosurf/t315_317_smoke.py
```

## Immutable original sources and SHA-256 digests

Compact public-safe CSV files are derived solely from the synthetic JSON outputs (all private `317real` real-cloud artifacts excluded; LF endings):

| File | Role | SHA-256 |
|---|---|---|
| `317/outputs/dev_records.json` | Immutable synthetic dev sweep (`660` rows) | `d45023d40ad1d307052c83c1bbccc40c465d6b09dd384773101c386fc3bb4264` |
| `317/outputs/summary.json` | Immutable synthetic dev summary | `d5df103c9c89bf1d3fbd2d20b22e6139472849af6437b62346b6ef56771f894d` |
| `317/run_all.py` | Existing deterministic synthetic sweep script | `4534705e552f1d2e1e384fe4bad8f874398dbd72734a8da26d11282009147d36` |
| `317real/outputs/synthetic_loop.json` | Immutable synthetic block visibility loop (`9` steps) | `f6ecb8a975e11e0aa4a4f296d4734923c11de82da33530e62c385c04c38e1755` |
| `dev_wall_records.csv` | Compact synthetic dev table (`660` rows, LF) | `50c6c4886f1735089bc30a78dd9c9eb69b44cc478869dcdeb0fa4c269169dd71` |
| `synthetic_block_loop.csv` | Compact synthetic block loop (`9` rows, LF) | `79bbd20dd5cf4a7679fa64351fb71346f7d6b350ba5438545b24f295657851ad` |

No private Nanosurf point clouds, optical photos, `real*` files, `final_result.json` numbers, model weights, or local paths are included.
