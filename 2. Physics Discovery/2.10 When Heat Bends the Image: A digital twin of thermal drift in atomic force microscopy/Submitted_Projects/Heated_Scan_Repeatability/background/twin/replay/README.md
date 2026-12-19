# When the stage settles and the AFM image still moves

**Private research demonstration · 2.10.** This package reproduces a thermal forward model on one hypothetical atomic force microscope and two predeclared heating programmes. A flat stage command can coexist with changing internal gradients, relative displacement and image error. No physical experiment, control system or calibration policy was evaluated here.

[Read the comparison](RESULTS.md) · [Run the software](software/README.md) · [Inspect the equations](software/METHOD.md) · [Bring your own inputs](software/INPUTS.md)

## View the two scans

| Question | Open locally |
|---|---|
| Where did lateral motion move surface features? | [Reference, distorted images and signed errors](plots/height-maps.png) |
| How do the two thermal histories differ? | [Matched 64 and 112 second holds](plots/compare.png) |
| Why can motion continue through a plateau? | [Holder geometry and simulated thermometer readings](plateau/hold.png) |
| What did the four corner sensors register? | [Programme A](plots/response-A.png) · [Programme B](plots/response-B.png) |
| What portion of height error is vertical? | [Component maps](plots/height-components.png) |

For vector figure labels, each PNG has a sibling SVG. Numeric records include [A temperature and displacement](numeric/A/response.csv), [B temperature and displacement](numeric/B/response.csv), [A pixel trajectory](numeric/A/trajectory.csv) and [B pixel trajectory](numeric/B/trajectory.csv). The height origin and position conventions are in [INPUTS.md](software/INPUTS.md). No alignment by ground truth or flattening was applied.

## Check the existing outputs

Use an existing Python environment with [the software requirements](software/requirements.txt). From this folder, the following operations only verify saved outputs.

~~~sh
shasum -a 256 -c MANIFEST.sha256
python3 -IB verify.py
~~~

The independent calculation reassembles XYZ motion from the saved thermal states, convolves sensor signals with their exponential response, recomputes pixel timestamps and checks bilinear sample heights against the original padded surface. It verifies both heater programmes and the plots’ source digests. The test uses no physical data and does not rerun the simulation.

To reproduce the thermal twin from source on your own machine, see [software/README.md](software/README.md). To reproduce just the secondary endpoint schematic from the saved records, use `python3 -IB hold_snapshot.py --results numeric --out ../fresh-schematic`. All computing is local. No external service, device or model asset is needed. The numerical inputs and release hashes are recorded in [RECEIPT.json](RECEIPT.json). Use a private copy for review. [Attribution and scope](software/NOTICE.md).

**Verification history.** During packaging, the malformed-programme test refused its input before making a directory. An initial test harness expected that directory to exist and unintentionally recomputed the unchanged A fixture once in a temporary extraction. The harness stopped at its failed assertion. The disposable copy was not read, scored, plotted or used as evidence. The original sealed A and B records are preserved. Subsequent verification used static checks or explicit refusal conditions only, without a further forward solve.
