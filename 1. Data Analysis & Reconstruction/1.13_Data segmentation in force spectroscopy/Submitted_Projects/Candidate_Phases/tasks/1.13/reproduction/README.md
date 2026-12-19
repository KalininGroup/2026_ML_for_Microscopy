# 1.13 · Segment force spectroscopy maps

On six closed WaveMode polymer scans, the post hoc v5 counter passed the local joint count-and-location morphology proxy check (B6: `K = 2` and height-mask balanced accuracy `>= 85.0%`) on **6/6** scans versus **4/6** for adhesion Otsu, **3/6** for fixed-two k-means (`P23a` = `84.8%`), **3/6** for silhouette k-means, and **2/6** for the frozen counter (`P22c` had `92.9%` balanced accuracy but returned `K = 3`). On four presumed one-phase crops, post hoc v5 scored **4/4** versus **3/4** frozen and **0/4** always-two. On the 144 paired simulated maps (all point estimates including uncertain answers), exact-count accuracy dropped from **97/144** (67.36%) frozen to **65/144** (45.14%) for post hoc v5 (`-32` exact matches, `-22.22` pp), with errors outside `not_sure` rising from **25** to **75**.

## Offline verification (stdlib only, no raw data)

Requires Python 3.10 or later and no third-party packages. Works from any working directory and rejects file tampering even with `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

This verifies the SHA-256 digests of `evidence_scans.csv` (11 rows: 6 closed, 4 crops, 1 dev), `evidence_simulation.csv` (144 paired rows across 7 simulation suites), and all 12 standalone solver files under `solver/`, then recomputes every B6 proxy count, B1 recipe-count baseline, crop count, simulation exact count, and `not_sure` accounting breakdown directly from the saved rows.

## Deeper rerun with organizer inputs

No raw `.nhf` scans, generated label maps (`.npz`), or organizer images are distributed in this package. The standalone solver missing from repository `main` (`4c8fc35`) is included cleanly under `solver/` (`c113.py`, `v3.py`, `v4.py`, `v5.py`, `feat_dev.py`, `crops.py`, `ref.py`, `nsio.py`, `frozen/features.py`, `frozen/methods.py`, `frozen/frozen_hashes.txt`).

### Dependencies and inputs

- Python 3.10+ (tested with 3.12), `numpy`, `scipy`, `h5py`, `matplotlib`, `scikit-learn` (see `solver/requirements.txt`).
- Organizer Nanosurf WaveMode `.nhf` files from [MIC 3](https://kaliningroup.github.io/mic_hackathon_3/) task 1.13 placed in a local directory referenced by `NHF_DIR` (exact filenames mapped in `solver/nsio.py`).
  - Development keys: `S20`, `P22a`, `P22d`
  - Closed keys (guarded by `OPEN_CLOSED=1` in `solver/nsio.py`): `S13`, `P22b`, `P22c`, `P23a`, `P23b`, `P23c`
- Optional simulation generator (for regenerating the 144 simulated maps without organizer `.nhf` files): extract the pinned simulation code from clean `origin/frane` commit `8884e4f` outside this package:

```sh
scratch=$(mktemp -d)
git -C /path/to/microscopy-repo archive 8884e4f \
  tasks/1.13-frane/solutions/frane/frozen/sim_data.py \
  tasks/1.13-frane/solutions/frane/v2/hard_sim.py \
  tasks/1.13-frane/solutions/frane/v2/newmaps.py | tar -xf - -C "$scratch"
```

### Running the solver in an isolated scratch copy (development scans)

Copy `solver/` to an empty directory outside Git, create `out/`, and point `NHF_DIR` at authorized organizer inputs. Do not publish generated `.npz` label maps or organizer imagery.

```sh
work=$(mktemp -d)
cp -R solver "$work/solver"
cd "$work/solver"
mkdir -p out
export NHF_DIR=/path/to/authorized/nhf_dir
python3 -B c113.py S20 P22a P22d
python3 -B v5.py S20 P22a P22d
```

To inspect the closed keys on authorized data (only when intentionally auditing locked scans in isolation), set `OPEN_CLOSED=1` and run `c113.py` followed by `v5.py` for `S13 P22b P22c P23a P23b P23c` and crops `P22b:L P22b:R P22c:L P22c:R`.

## Immutable original sources and SHA-256

All packaged evidence rows and solver files are projected or copied verbatim from immutable sources (`main` `4c8fc35`, `origin/frane` `8884e4f`, and the corrected local archive `1.13/corrected`):

| Source (relative / logical origin) | SHA-256 | Role |
|---|---|---|
| `8884e4f:tasks/1.13-frane/solutions/frane/frozen/features.py` | `417ed69e8f78363faece0197e6ed43783e0df7b298df9671b56b87be7a67f109` | Frozen feature extractor (verbatim in `solver/frozen/`) |
| `8884e4f:tasks/1.13-frane/solutions/frane/frozen/methods.py` | `ad40aa0eee10b5adf6acfa529a9b8f794343688d5f234913af62926a869efa90` | Frozen VPR counter (verbatim in `solver/frozen/`) |
| `8884e4f:tasks/1.13-frane/solutions/frane/frozen/frozen_hashes.txt` | `09908a672afe4e26fc9fc80854a0b0c528736ef1549d63bce93c6a9a436e7fbc` | Frozen digest lock (verbatim in `solver/frozen/`) |
| `1.13/corrected/code/c113.py` | `a13cc1f9a7af11de9e0ed6c8a593596132d90f29f6d156751da27f9f298cbbda` | Portable frozen runner (verbatim in `solver/`) |
| `1.13/corrected/code/v3.py` | `3fc90420dade02371c1b7a79ad3fa81e22170217a1625daa9bb525686b2ec678` | Flat-baseline & line-step repair (verbatim in `solver/`) |
| `1.13/corrected/code/v4.py` | `b876528603ce41916041e72416323e1fdca94db4d1c2259a0f80dba494f3d4b0` | Field-corrected feature pipeline (verbatim in `solver/`) |
| `1.13/corrected/code/v5.py` | `6cfe428acad2f11f3379a2fc9958fac7eccda1d5a11ec8c4b2bb373c2dfee99a` | Post hoc v5 small-phase override (verbatim in `solver/`) |
| `1.13/corrected/code/feat_dev.py` | `3e30390d06e753417a24dc6ac2003b25d0f22c9ca07318851057c720914521f5` | 9 robust curve features (verbatim in `solver/`) |
| `1.13/corrected/code/nsio.py` | `3aaa82db0ecfdc12447c9de287912a139a594dacbba58aaaae472dd34a8936eb` | Portable `NHF_DIR` reader (verbatim in `solver/`) |
| `1.13/corrected/code/crops.py` | `ac8cbbcf5020b1da7a89fc932411b7902e5be70cd39595be541a687146034c8d` | Height-selected one-phase crop boxes (verbatim in `solver/`) |
| `1.13/corrected/code/ref.py` | `a6e2eddb3254a7e33f504e018538da3fa84da22fe07e8657e63a9b9ba484ccf7` | Height-mask morphology proxy reference (verbatim in `solver/`) |
| `1.13/corrected/code/c113_S13.json` | `c9fe655aa14b3388d0a42e0e3df93c0401d21bdd389e8620d5549901a8e3eea8` | Original frozen scan output (`S13`) |
| `1.13/corrected/code/c113_P22b.json` | `123e2f6b0d4b1b72921fdafe74c4c5b85c2c29f8fa54ad8fcd039194f57676b3` | Original frozen scan output (`P22b`) |
| `1.13/corrected/code/c113_P22c.json` | `3da9b753965fb5ad01113bb931ff0284459dc513961216073379b6d8ed7b042f` | Original frozen scan output (`P22c`) |
| `1.13/corrected/code/c113_P23a.json` | `774564695bb193e121ceb2dcce9d9fe84d869e40d211de00b7f325cc87c35d10` | Original frozen scan output (`P23a`) |
| `1.13/corrected/code/c113_P23b.json` | `5d3fbd2058d183b99a7a03b463e107fd748502da7f0097a9990881f0112b2aec` | Original frozen scan output (`P23b`) |
| `1.13/corrected/code/c113_P23c.json` | `bd613721c213eeff6e649b02cfa5791375dadcaf72fbad8d18f032ee820a2d9c` | Original frozen scan output (`P23c`) |
| `1.13/corrected/code/c113_P22b_L.json` | `f73df92f7591373a8d9657450967754715a88a889c2ffe3d5d93ba94648e9a43` | Original frozen crop output (`P22b_L`) |
| `1.13/corrected/code/c113_P22b_R.json` | `9a28f5bfc81515421b436ae20fe270db5e60a21170f15323a8112a0b26bf5fc2` | Original frozen crop output (`P22b_R`) |
| `1.13/corrected/code/c113_P22c_L.json` | `40addd66066a1e02774292c14c13cb4f8e947b3c537cc0598599f2bd9d213546` | Original frozen crop output (`P22c_L`) |
| `1.13/corrected/code/c113_P22c_R.json` | `d4c7cd55ce273ad45473a34855cb897076ea5e543cb0aab684759dc6aa2edde2` | Original frozen crop output (`P22c_R`) |
| `1.13/corrected/code/c113_P22d.json` | `06dd7bb5df88accdd62c3272afaa88217cb913c947eb9352f48a03d6ae3eaba9` | Original frozen dev scan output (`P22d`) |
| `1.13/corrected/code/v5_S13.json` | `bbde5825771b79204fc09d2c215c91367c54a7234b9628ca53ce9bf10784f971` | Original v5 + B6 proxy output (`S13`) |
| `1.13/corrected/code/v5_P22b.json` | `f5ac528857b8b706eb0cf9b4197c6407d5dc5f9f598ad56258322f394d49b34f` | Original v5 + B6 proxy output (`P22b`) |
| `1.13/corrected/code/v5_P22c.json` | `1af8844b858fd3e5ddf988755fb271b2cc1206d7b66cba4b7f8605d9709f320a` | Original v5 + B6 proxy output (`P22c`) |
| `1.13/corrected/code/v5_P23a.json` | `0441a48fd39dfc539a1673e9e7b3a71383717f6158735ec6cda4d641ec83ffe9` | Original v5 + B6 proxy output (`P23a`) |
| `1.13/corrected/code/v5_P23b.json` | `d7196c6546e6c298fe6f60c968c619ac41cdde7acc4751c712e58b05762fd82f` | Original v5 + B6 proxy output (`P23b`) |
| `1.13/corrected/code/v5_P23c.json` | `6a279db117ec28dfe57ee31f4a1ddfb26da1b6820ef4fd993ff09b1ce56fa708` | Original v5 + B6 proxy output (`P23c`) |
| `1.13/corrected/code/v5_P22b_L.json` | `f61b5fe2c282c001297516d75993607e11049af0b2f5e6354b410200267bb40b` | Original v5 crop output (`P22b_L`) |
| `1.13/corrected/code/v5_P22b_R.json` | `300bf21e5c40b1571d69cac2735dea8199bb990533ee3d7f3c0634ebdf092bd6` | Original v5 crop output (`P22b_R`) |
| `1.13/corrected/code/v5_P22c_L.json` | `e2bd3bec5898971d876ac7c702008ebb3154d39c1105aa1b73c0e80413baae22` | Original v5 crop output (`P22c_L`) |
| `1.13/corrected/code/v5_P22c_R.json` | `9dedbd10720e148608060da00a3ee4394297434dcabdbcd29ca7437fb3d61b56` | Original v5 crop output (`P22c_R`) |
| `1.13/corrected/code/v5_P22d.json` | `76f94349efc11ff7aaa647764317b440e5ec73227df6a8b2823567d28e8f1bfa` | Original v5 dev output (`P22d`) |
| `8884e4f:.../v2/saved/newmaps_similar12.json` | `025a09840ee251b85c1689b509deb555484e92636620d5a1b6bf529701b7645d` | Original frozen simulation suite (20 rows) |
| `8884e4f:.../v2/saved/newmaps_similar30.json` | `6a62cc480489e935ff3772306e32874a92d3bdbc935e42da1800bac0ae055c99` | Original frozen simulation suite (20 rows) |
| `8884e4f:.../v2/saved/newmaps_soft.json` | `96ba5a2677d2717a1eb1c4d15ae7c94fe21622ffd4d3be72194b7fed9e515082` | Original frozen simulation suite (20 rows) |
| `8884e4f:.../v2/saved/newmaps_standard.json` | `afea3873e53a917caed808fe1665671727060f38ee8423a262890e7f360f1c54` | Original frozen simulation suite (24 rows) |
| `8884e4f:.../v2/saved/newmaps_thick_multi.json` | `3a88ebd2625994133c2c603c51a8484c1db655bd5f019a27191a7a3e94f4ab3c` | Original frozen simulation suite (20 rows) |
| `8884e4f:.../v2/saved/newmaps_thick_null.json` | `ebcf3120610360b843cb42a3cf2927a00f989ae443ed186047866d6f65a05607` | Original frozen simulation suite (20 rows) |
| `8884e4f:.../v2/saved/newmaps_wear.json` | `81fc20b1adbb92b7a3feb075e69826ea6521d442d6a017ac84ab5552964eb99b` | Original frozen simulation suite (20 rows) |
| `1.13/corrected/code/simulation_v5.json` | `80bf5126a2df8c1be39296eab8812f5bbf7da13e6504b44eb6b0a49d15e38d1f` | Original post hoc v5 simulation suite (144 rows) |

## Verification scope and limitations

- Offline replay verifies integrity and exact arithmetic against the saved per-scan and per-map rows; it does not rerun WaveMode `.nhf` ingestion or re-simulate force curves.
- Height-derived PS masks (`solver/ref.py`) are morphology proxies without chemical ground-truth labels.
- Post hoc v5 was developed after the original frozen counter; while it improves closed B6 proxy passes (6/6 vs 2/6) and crop specificity (4/4 vs 3/4), it loses 32 exact matches on the 144 simulated maps (65/144 vs 97/144) and increases errors outside `not_sure` from 25 to 75.
- Seven PS-LDPE scans share one area and probe (`P23a/b/c` repeat droplets from dev scan `P22d`); `S13` is the only closed scan of a new area.
- Earlier external ten-map checks (frozen 7/10 vs always-two 9/10, three block copolymer misses) were not evaluated with v5; external datasets (Zenodo 15326266, 4TU 9d5817d4-b63f-42e9-a97b-678285d6f56d) are not redistributed here.
