# 1.14 Rebuilding force curves from fewer points

> **In one sentence:** yes, fewer points are enough if the curve is low-pass filtered before points are removed: **1 point in 8** on a slow lever (77 of 612) and **1 in 4** on Nanosurf's WM0.8PTD (75 of 300, 42 of 166), rebuilt with a plain cubic spline, give the curve back with a typical rms deflection error of 0.05-0.2 nm, leave adhesion, slope and energy loss closer than two scans of the same pixel are, and make the files 3 to 6.5 times smaller.

![Full curves and rebuilt curves, typical and worst, and one case with too few points](curves.png)

*Data: Nanosurf. Grey: the full curve. Red: rebuilt from the blue points. Left: the typical curve (median error) of 4,000 random ones. Centre: the worst of the 4,000. Right, the failure: with half as many points the ringing is wrong. Maps shown: slow lever map 1 and WM0.8PTD at 10 kHz; the free motion of the cantilever is subtracted.*

| | |
|---|---|
| Status | solved for stored curves thinned by computer; not tested on an instrument that records fewer points |
| Data | real: two maps of a PS-LDPE blend, slow lever (4.9 kHz), and two of an SBS-PS blend, WM0.8PTD (10 and 18 kHz) |
| Please check first | does the instrument filter, average or only drop samples when it records fewer points (`down_sample_factor`)? Only the filter passes on all maps. A microscopist of the team sees no indication of any of the three. Our reading: this does not settle it, only a test recording or Nanosurf can |
| Checked by a microscopist of the team | the adhesion does not need to be better than 0.02 nN |

## The problem
Every pixel stores a force curve at 3 million samples per second: up to 690 MB per map. Do fewer points plus a reconstruction give similar or good enough results?

**The gain is smaller files, not speed.** In air the ringing of the cantilever spoils force curves above about 10 % of its resonance (Gunstheimer et al.), however few points are stored.

**Adhesion**: largest pulling force. **Slope**: bending per nanometre of travel in contact; 1 = rigid. **Energy loss**: per cycle.

## The method
**Filter, then decimate, then a spline.** An anti-alias low-pass filter (cut-off at half the new sampling rate) removes the oscillations that fewer points cannot hold; then 1 sample in s is kept (decimation); a plain cubic spline, with nothing to train, rebuilds the curve. Dropping samples without the filter fails because of aliasing: ringing too fast for the new sampling folds back as a false, slower wiggle. For comparison: the average over s samples, and dropping with no filter.

## Result 1: size and curve error
Measured on files that were written, read back and compared with **all** curves of the map, both scans (131,072 or 524,288 curves).

| | Slow lever, 1 in 8 (two maps) | WM0.8PTD 10 kHz, 1 in 4 | WM0.8PTD 18 kHz, 1 in 4 |
|---|---|---|---|
| File as stored (MB) | 686 | 90 | 55 |
| **Lossless compression only**, no error | 354 / 358 | 46 | 28 |
| **Fewer points only** | **105** | **26** | **17** |
| Both together | 71 | 17 | 12 |
| Curve error, rms: median / 95 % of the curves / worst (nm) | 0.20 / 0.30 / 0.60 and 0.21 / 0.26 / 0.67 | 0.06 / 0.14 / 0.34 | 0.05 / 0.09 / 0.26 |

**Compress first:** the instrument stores the curves uncompressed, and lossless compression alone halves the file. With plain HDF5 compression, which any HDF5 program opens, it is 380, 49 and 30 MB; the table stores differences between neighbouring samples, which need a running sum when read. Of the saving by fewer points, 20 MB (slow lever) and 5 MB come only from writing each scan as one block instead of one chunk per curve.

## Result 2: how many points are needed
**One rule for both probes:** adhesion, slope and energy loss may each move by more than the yardstick in at most 5 % of the pixels. The yardstick is the typical change between the two scans of the same pixel (adhesion 0.26 nN on the slow lever, 0.31 and 0.20 on WM0.8PTD).

| Points removed by | Slow lever | WM0.8PTD |
|---|---|---|
| **low-pass filter, then 1 in s** | **holds to 1 in 10**; we advise 1 in 8 | **holds to 1 in 4** |
| average over s samples | holds to 1 in 9 | 1 in 3; at 1 in 4 the slope fails in 14 % of the pixels at 18 kHz |
| dropping samples, no filter | fails even at 1 in 4 (slope, 6 % on one map; 24 % at 1 in 8) | 1 in 3; at 1 in 4 the slope fails in up to 30 % |
| *looser rule:* median error below the yardstick, samples dropped | 1 in 11 | 1 in 6 |

With dropped samples the result depends on which sample comes first; the worst of several starting points counts.

Median errors with the filter, two maps each:

| | Adhesion (nN) | Slope | Energy loss (aJ) |
|---|---|---|---|
| Slow lever, 1 in 8 | 0.007 / 0.013 | 0.001 / 0.002 | 1.8 / 2.5 |
| change between two scans | 0.26 / 0.26 | 0.008 / 0.013 | 76 / 65 |
| WM0.8PTD, 1 in 4 (10 / 18 kHz) | 0.013 / 0.024 | 0.003 / 0.008 | 0.4 / 0.4 |
| change between two scans | 0.31 / 0.20 | 0.027 / 0.033 | 12.5 / 4.5 |

**Is machine learning needed?** Not at these settings. Tried on the slow lever only, on places not used in training: at 1 in 8 a small neural network and the spline rebuild the curve equally well (0.27 / 0.22 against 0.24 / 0.21 nm rms, two maps). At 1 in 16 the network is better (0.76 / 0.81 against 0.98 / 1.58 nm), but its slope error exceeds the yardstick on both maps. A principal-component basis is better than the spline on one map and worse on the other. On WM0.8PTD no network was tried.

**Even simpler:** straight lines between dropped samples at 1 in 4 on WM0.8PTD fail in adhesion in 11 % of the pixels, the spline in none or 0.4 %.

## Why we believe it
- The spline has nothing to train, and a second draw of 4,000 random curves per map confirmed the first analysis at 1 in 8 and 1 in 4.
- We looked at typical and worst curves of all four maps. The one visible loss is the sharp spike at the jump into contact on stiff areas (4-5 nm in the worst slow-lever curve).
- Accuracy is a different matter: against the true force of a simulator (5,775 curves) the *full* curve reads the adhesion 6-8 % too high; thinning leaves that unchanged (`adhesion_truth.py`).

## Limits and open doubts
- **The slower recording is simulated.** To settle it: one place recorded with `down_sample_factor` 1, 2, 4, 8 and 1 again. Files already stored can be filtered and thinned as here.
- **The rule was fixed after seeing these maps**, and no map of another place exists to test it. The five other recordings of the same place on the slow lever pass at 1 in 8 with the filter (at most 0.7 % of 4,096 pixels each). Its 5 % and its yardstick are our choice; averages over many pixels may need smaller errors.
- **Two maps per probe, one sample each.** Another lever or frequency needs its own number, set by its ringing period: 39 samples on the slow lever (ringing near 77 kHz), 11.5 on WM0.8PTD. Filtered, the slow lever passes at 1 in 10 (3.9 points per period), fails at 1 in 11 on one map (3.5); WM0.8PTD passes at 1 in 4 (2.9), fails at 1 in 5 at 18 kHz (2.3). Below 2 points per period nothing rebuilds the ringing.
- **The contact point is more delicate.** On the slow lever at 1 in 8 it moves by 0-1 samples with the filter and by 5 (4 nm) without, on stiff areas, with our earlier method. The [joint network of 1.15](../c1_15_joint_contact_point/README.md) was not tried on thinned curves.
- Slope and energy loss rest on the height calibration, estimated by us for the slow lever.

## How to run it
Install `../c1_13_15_wavemode_report/requirements.txt` and download the [challenge Drive folder](https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs): **only the 7 PS-LDPE files** in `data/1.13-15/` (they are numbered by name), the two WM0.8PTD files in another folder, named in the variable `WM08_DATA`. Run `python calibrate.py` in `../c1_13_force_segmentation`, then here:
- `python points_needed.py` (under a minute: result 2), `python figure_curves.py` (the figure);
- `python file_size.py FILE.nhf 4` (8 for the slow lever; 10 s to 2 minutes: result 1).
- The first analysis, with the network: `python run_recon.py --steps 4,8,12,16,32` (5 minutes with a graphics card), `python limit.py SBS-PS_example_data.nhf` (the example map inside the `nanosurf` package), `tails.py`, `adhesion_truth.py`; its errors against points kept are in [c114.png](c114.png).

The numbers are in `results/`. The [one-command report](../c1_13_15_wavemode_report/README.md) uses the same curves for 1.13 and 1.15.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Gunstheimer et al., *Small* 2025, [doi 10.1002/smll.202507640](https://doi.org/10.1002/smll.202507640): force formula, the 10 % limit.
- [`nanosurf`](https://pypi.org/project/nanosurf/) 2.0.7 (MIT). Data: Héctor Corte-León and Hans Gunstheimer (Nanosurf). Figures made from these data are shown with permission of Nanosurf; the data files are not included here and come from the challenge page.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
