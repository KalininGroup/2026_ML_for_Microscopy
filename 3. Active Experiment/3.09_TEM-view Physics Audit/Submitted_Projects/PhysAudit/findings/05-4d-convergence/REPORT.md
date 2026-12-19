# Finding: 4D-STEM records one convergence angle and reports another

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Reproduce

Run `python repro.py` to measure the bright-field disc in four raw cubes. The shorter check prints 17 and 30 mrad for the same instrument state.

```python
import temview_kit as tk
t = tk.connect()
t.set(mode="stem")
t.set(specimen="gr", kV=300, corrector=True)
t.set(convergence_mrad=17)
t.set(mode="4d")
t.set(convergence_mrad=30)
t.acquire()
print(t.state()["convergence_mrad"], t.abtem_request()["optics"]["semiangle_mrad"])
```

## What should happen

The state and bridge should report the semi-angle used to form the beam. [Kirkland (2011)](https://pubmed.ncbi.nlm.nih.gov/21939617/) motivates testing aperture dependence. The geometrical check follows from the circular pupil. On thin graphene we average all scan positions, segment the central connected disc at half its central intensity and multiply its equivalent radius by the angular pitch of 1.709 mrad/px.

| Previous STEM (mrad) | 4D command and bridge (mrad) | Disc (mrad) | State (mrad) |
|---:|---:|---:|---:|
| 17 | 15 | 14.72 | 17 |
| 17 | 25 | 24.71 | 17 |
| 17 | 30 | 29.70 | 17 |
| 28 | 15 | 14.72 | 28 |

![Requested angle, independent angular ruler and stale state](figure.png)

The two 15 mrad acquisitions isolate the history dependence. The disc measurement is stable while state moves by 11 mrad. Radii span 8.6–17.4 pixels with a 32-pixel half-field. The error stays below 0.3 mrad, well inside the registered 1.5-pixel bound. In the separate registered state sweep conventional STEM passed 4/4. The 4D readback was fixed at 22 mrad and passed only the coincident 22 mrad setting. The initial 80 kV, 10 mrad disc was too small for reliable segmentation and is excluded.

## How much it matters

A 30 mrad acquisition labelled 17 mrad misstates the aperture by 43%. A diffraction-limited width inferred using the inverse semi-angle would be 76% too large. Users can recover the correct semi-angle from the exported abTEM request.


## Suggested fix

The scripting state builder at `js/scripting.js:124` always returns `S.alpha`. The active pupil in `js/sim.js:180` uses `S.alpha4d` for 4D-STEM. Select the same mode-specific value in the state builder, as the connection metadata already does in `js/connect.js:21`. Leave the beam calculation and conventional STEM settings unchanged.

[Candidate patch](../../patches/05-4d-convergence.patch) · [Before and after checks](../../results/patch_validation.json). Run `make verify-patches` at the audit root to test the combined patch set in a temporary checkout.
