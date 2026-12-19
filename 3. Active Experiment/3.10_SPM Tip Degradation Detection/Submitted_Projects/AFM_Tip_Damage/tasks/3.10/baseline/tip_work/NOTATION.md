# NOTATION.md — Canonical Symbols, Units & Data Schema

## 1. Coordinate & Physical Conventions

| Symbol | Units | Meaning |
| :--- | :--- | :--- |
| $x \in \{0, \dots, N_x - 1\}$ | px | Fast-scan axis index (columns, left-to-right for trace, right-to-left for retrace) |
| $y \in \{0, \dots, N_y - 1\}$ | px | Slow-scan axis index (rows, top-to-bottom scan progression) |
| $\Delta x, \Delta y$ | nm/px | Physical pixel pitch along fast and slow axes |
| $S(x, y)$ | nm | True underlying sample surface topography |
| $T_y(u, v) \le 0$ | nm | 2D tip height profile active during scan line $y$, with apex at $T_y(0, 0) = 0$; $u$ indexes columns (fast-scan $x$), $v$ indexes rows (slow-scan $y$). Under `D-004` ($I(x,y) = \max_{u,v}[S(x-u, y-v) + T_y(u,v)]$), a lobe at $(+\Delta u, +\Delta v)$ produces a ghost feature at $(+\Delta u, +\Delta v)$ relative to the main feature. |
| $\check{T}_y(u, v) = T_y(-u, -v)$ | nm | Inverted (reflected) tip kernel for Villarrubia morphological dilation |
| $I(x, y)$ | nm | Simulated (or measured) AFM height image: $I(x, y) = \max_{u, v}[S(x-u, y-v) + T_y(u, v)] + \eta(x, y)$ |
| $\eta(x, y)$ | nm | Combined imaging confounders (thermal drift, background bow, $1/f$ line offsets, sensor noise, feedback parachuting) |
| $R(y)$ | nm | Effective tip apex radius at scan line $y$ ($R_0$: initial sharp radius) |
| $\alpha$ | deg | Tip cone half-angle measured from the vertical axis |
| $y_0$ | px (row) | Ground-truth onset scan line of tip degradation (`null` / `-1` for clean negative controls) |
| $\hat{y}_0$ | px (row) | Predicted onset scan line from a causal detector |
| $p(y) \in [0, 1]$ | — | Causal degradation probability output at scan line $y$ using only rows $0 \dots y$ |

## 2. Degradation Classes

| Class ID | Label | Description |
| :--- | :--- | :--- |
| `0` | `clean` | No tip degradation; normal noise/drift/bow confounders only (`y_0 = -1`) |
| `1` | `gradual_blunting` | Continuous apex radius growth $R(y)$ starting at $y_0$ |
| `2` | `abrupt_fracture` | Step increase in $R$ and/or apex flattening at $y_0$ |
| `3` | `double_tip` | Secondary apex offset by $(\Delta u, \Delta v, \Delta z)$ appearing at $y_0$ |
| `4` | `debris_pickup` | Randomly selected from 10 distinct debris shapes/types at $y_0 \in [103, 921]$; no forced Z-jump (`D-010`) and persists for the entire scan session (`D-013`) |

## 3. Canonical Per-Sample Dataset Schema (Frozen at Gate G1, `D-009`)

Each scan `scan_<split>_<id>.npz` stores:
- `height_trace`: float32 array `(1024, 1024)` in nm (fast-scan `+x` trace topography $I_{\text{trace}}$)
- `height_retrace`: float32 array `(1024, 1024)` in nm (fast-scan `-x` retrace topography $I_{\text{retrace}}$)
- `true_surface`: float32 array `(1024, 1024)` in nm (ground-truth $S$, `train`/`val` only)
- `tip_radius_per_line`: float32 array `(1024,)` in nm (`train`/`val` only; nominal $R_0 = 2.0\text{ nm}$, $\alpha = 15^\circ$)
- `tip_kernel_pre`, `tip_kernel_post`: float32 arrays `(K, K)` in nm (`train`/`val` only)
- `manifest_<split>.json`: `scan_id`, `file`, `sha256`, `pixel_size_nm` (`1.0` or `5.0`), `fov_nm`, `sample_source`, `sample_category`, `nominal_R0_nm`, `nominal_alpha_deg`, `degradation_class`, `onset_line` (`y_0`), `detach_line`, `tip_params`, `seed`
