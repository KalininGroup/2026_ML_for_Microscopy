# Which early observations help recover an initial phase map?

**Separate simulation and transfer comparison.** Each estimate spends 16 object exposures and 16 independent reference exposures. The question is how to combine those frames when the specimen changes. This example does not issue physical measurements, choose a winner from the input, authorize any tile, trigger an acquisition or estimate a hardware dose.

**Main result.** In the original camera model, a physical fit that knew three possible time profiles recovered 438 of 640 changing maps. The local network recovered 277. A physical template that estimated the temporal amplitudes freely still recovered 415. When the camera and changes shifted, a different physical control recovered 461 of 640 maps after global phase alignment, versus 419 for the local network. The pulse cases challenge any single recommendation. See the [full comparison and costs](EVIDENCE.md). The [regional stopping study](../study/science/ACQUISITION.md) used different fields and a different error criterion.

## Quick check

Run these commands in `motion-check/`. Use a Python environment with the [two pinned packages](requirements.txt). The checks used CPython 3.12.12, NumPy 2.3.5 and SciPy 1.17.0 on an Apple silicon Mac. No Torch, service, GPU or training file is needed. If starting offline, point `WHEELHOUSE` at compatible local wheels and use a fresh environment.

~~~sh
ENV_ROOT="$(mktemp -d)"
python3.12 -m venv "${ENV_ROOT:?}/env"
. "${ENV_ROOT:?}/env/bin/activate"
python -m pip install --no-index --find-links "${WHEELHOUSE:?}" -r requirements.txt
python -m pip check
~~~

Verify the package and run the examples with Python assertions enabled.

~~~sh
shasum -a 256 -c SHA256SUMS
python -IB test_demo.py
python -IB run.py evidence
python -IB run.py demo
WORK="$(mktemp -d)"
python -IB run.py demo --case two_regions --out "${WORK:?}/demo"
python -IB run.py demo --case drift_pulse --out "${WORK:?}/pulse"
~~~

`evidence` displays the archived complete-map counts for the twelve implemented estimates from a 55-method comparison. `demo` computes estimates from new deterministic arithmetic on a noiseless drawing. The six examples are `steady`, `step`, `two_regions`, `pulse`, `phase_drift` and `drift_pulse`. Only the last two contain varying global phase offsets and they return the aligned path only. They illustrate the offset handling. They do not simulate the full shifted physics.

The JSON lists the RMS change from each path's pooled estimate in milliradians across the interior. For the default drawing, raw local changes the map by about 51.2 mrad and raw elliptic5 by 60.8 mrad. A greater change is neither evidence of lower error nor a confidence measure.

## Compare your own simulation

To replay the two synthetic input files from the same shell, run

~~~sh
python -IB run.py compare "${WORK:?}/demo/pairs.npy" --path both --simulation --confirm-model --fixed-piston --ramp-bound-mrad 0 --out "${WORK:?}/mine"
python -IB run.py compare "${WORK:?}/pulse/pairs.npy" --path aligned --simulation --confirm-model --ramp-bound-mrad 0 --out "${WORK:?}/aligned"
~~~

Replace the input and output paths only after checking these requirements.

- **Simulation only.** The two confirmation switches mean the source is simulated, the acquisition convention below is known, and the assumptions are appropriate for diagnostic comparison. No recording, phase image, clipped or unsigned data of uncertain polarity are supported.
- **Input shape.** Use one ordinary, uncompressed C-order little-endian uint16 NumPy .npy v1 or v2 file of shape (16, 2, 128, 128). Each chronological pair has the object first and the matched empty reference second. Values are unnormalized individual counts from 0 through 65,534. Do not cast unknown detector units or pre-sum frames. The loader rejects malformed files, symbolic filenames, extra arrays, constant images and a dominant nonzero peak away from the expected carrier.
- **Geometry.** Use a registered detector grid with signed horizontal carrier +28 Fourier bins in both arms. The positive branch must be checked independently. For real-valued intensities its sign cannot be inferred from magnitude. Both paths use an aperture flat through radius 4 and cosine tapered to zero at radius 8.
- **Reference.** The background must be transferable between object and reference. The horizontal coefficient bound is supplied independently in mrad per 64 columns, from 0 through 10. The examples use zero by construction. The CLI records the bound but does not correct or detect it. The archived success comparison used the full 10 mrad allowance. Unknown background, a different time history or unrecognized phase wraps can invalidate every map.
- **Observation choice.** Select `--path raw`, `aligned` or `both` before looking at a result. Raw summation requires an additional `--fixed-piston` declaration that global fringe phase remains fixed, an unambiguous phase branch and the five exposure groups described below. In the native study each exposure has the same illumination and visibility, with Poisson counts. The aligned path estimates and removes a spatially constant phase offset in each arm before summation. This cannot correct spatial drift, spatially varying reference errors or object motion. The checks do not establish that the physical assumptions hold.

### Six estimates per observation path

| Key after `raw_` or `aligned_` | Estimate and assumption |
|---|---|
| `pool` | Full 16-object estimate using all 16 references. |
| `global` | Learned temporal mixture shared over the whole image. |
| `local` | Matched network with a spatially varying temporal mixture. |
| `elliptic5` | Physical fit for up to two localized changes. It uses **privileged timing information** about the three monotone profiles in the native simulator. A reversal can defeat it. |
| `template5` | Similar localized fit, with four free temporal coordinates. It still assumes localized shapes. |
| `multiscale4` | Spatially smoothed temporal shrinkage across four scales. It has no supplied time profile. |

Raw observations use five consecutive object sums with lengths 1, 1, 2, 4 and 8. The aligned path uses weighted prefixes ending after pairs 1, 2, 4, 8 and 16. All prefixes on either path use that path's full reference. All methods share one exposure history. None exits early. The numerical suffixes 4 and 5 identify the preset detection thresholds. They are not confidence guarantees.

## Inspect outputs

Use a new folder under an existing writable parent. `summary.json` is written last. `estimates.npz` contains one zero-centered phase estimate per listed method in radians on the native 128-square grid. The corresponding `_gradient_yx` array has shape (2,112,112), in radians per pixel, with the row derivative first. Centered differences are evaluated before cropping the eight-pixel border. Only demonstrations save a further `pairs.npy`. The software does not copy user-supplied count files.

~~~python
import hashlib, json
from pathlib import Path
import numpy as np

folder = Path("/absolute/path/to/mine")
note = json.loads((folder / "summary.json").read_text())
assert note["decision"] == "withhold" and note["authorized_tiles"] == 0
assert hashlib.sha256((folder / "estimates.npz").read_bytes()).hexdigest() == note["estimates_sha256"]
with np.load(folder / "estimates.npz", allow_pickle=False) as estimates:
    for key in note["methods"]:
        phase = estimates[key][8:120, 8:120]
        dy, dx = estimates[key + "_gradient_yx"]
        print(key, phase.shape, dy.shape, dx.shape)
~~~

Exit 0 means the diagnostic completed. **All outputs remain withheld from quantitative interpretation.** A nonzero exit invalidates any partial output. Correct input problems before retrying with a new path. The [technical record](audit/README.md) describes exact checks against the frozen inference functions. The [study notes](EVIDENCE.md) separate the automated tests from retained scientific findings.
