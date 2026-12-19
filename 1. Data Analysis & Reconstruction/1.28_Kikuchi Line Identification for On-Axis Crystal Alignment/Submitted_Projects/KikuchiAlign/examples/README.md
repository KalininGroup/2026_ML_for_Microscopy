# Example patterns

Open any of these folders in KikuchiAlign with **Open folder**.

## `simulated_GaAs_200kV`

25 simulated GaAs patterns (512 × 512 px, 200 kV, 0.390625 1/nm per pixel; both stored in each file), near four zone axes:

| Folder | Zone axis | Patterns |
|---|---|---|
| `zone_001` | [0 0 1] | 5 |
| `zone_011` | [0 1 1] | 10 |
| `zone_111` | [1 1 1] | 5 |
| `zone_211` | [2 1 1] | 5 |

The holder tilt at which each pattern was made is in its name, for example `alpha_+3.426_beta_-0.101`.
With the current version the program names the right zone axis in all 25 (it calls [2 1 1] by its family name [1 1 2]),
and every answer lies within 0.21° of α 0°, β 0°.

## `measured_GaAs_FluCam_300kV`

Real patterns of a GaAs lamella, taken with the FluCam at 300 kV. The holder tilt is in each name in hundredths of a degree:
`FluCam -526 +288` means α −5.26°, β +2.88°.

| Where | What |
|---|---|
| top level | 19 patterns as `.emi` files |
| `tif` | 18 of the same acquisitions exported as TIF |
| `unknown_tilt` | 2 `.emi` and 2 TIF patterns whose tilt was not recorded |

The large scanning and HAADF images of the session (about 33 MB each) are not included.
Without them the program cannot suggest a tilt for the patterns in `unknown_tilt`; it gives only the total angle there.

Renamed from the originals: `FluCam CCD -791 +329 .tif` to `FluCam CCD -791 +329.tif`,
and `FluCam CCD UNKNOW.tif` and `FluCam CCD UNKNOWN.tif` to `FluCam CCD UNKNOWN 1.tif` and `FluCam CCD UNKNOWN 2.tif`.
