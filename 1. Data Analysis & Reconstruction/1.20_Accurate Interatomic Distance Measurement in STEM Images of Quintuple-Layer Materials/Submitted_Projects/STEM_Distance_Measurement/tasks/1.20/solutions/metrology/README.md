# 1.20 | Projected distance checks

Local experiments only. All errors are in picometers (pm). The supplied training recipe identifies a beta In₂Se₃ source, [100], 0.099172 Å/pixel. The proposal describes alpha. There is no alpha, experimental or official result here.

## Frozen comparison

Mean absolute error (MAE) on the same reference pairs for all seven methods. The adaptive fit jointly estimates overlapping intensity profiles and pools repeated rows with five independent offsets. Atomap + fit applies the same estimator to Atomap's Gaussian positions. The U-Net fit starts from heatmap centroids.

| Set | Frames | Shared / eligible | Atomap | Atomap + fit | U-Net + fit | U-Net misses / extras |
|---|---:|---:|---:|---:|---:|---:|
| Supplied training frames 200–999 | 800 | 121358 / 122455 | 5.3711 | 1.3413 | 1.0047 | 0 / 0 |
| New projected Gaussian test, 12 geometries | 396 | 60794 / 60794 | 2.4463 | 0.3220 | 0.1997 | 0 / 0 |
| Independent replay, 8 further geometries | 264 | 40417 / 40428 | 2.9897 | 0.4482 | 0.2553 | 0 / 0 |
| Idealized abTEM multislice, 1 geometry | 3 | 441 / 441 | 1.2176 | 0.6120 | 0.1332 | 0 / 0 |

- **Test**. U-Net + fit signed mean +0.0181, standard deviation 0.3923, MAE 0.1997 [0.1384, 0.2670]. Its MAE difference from Atomap + fit was −0.1223 [−0.2043, −0.0567]. Seeds 37, 0 and 73 gave 0.19967, 0.20082 and 0.20083. All three found all 35460 eligible columns with zero extras.
- **Review**. A separate reviewer replayed seed 37 on untouched inputs. The independent index-based scorer reproduced the common MAE to 1e−10 pm. The U-Net fit beat Atomap + fit on seven of eight geometries. Atomap missed 9 and added 5 columns. Atomap + fit missed 2 and added 2. The U-Net fit found all 23699. All three recovered the mean direction in each of 240 nonzero cases. Individual pair sign errors were 401, 1 and 0 out of 12056. Zero is same-frame subtraction. Mean per-pair absolute response errors across those changes were 1.415, 0.233 and 0.127 respectively.
- **Limits of the gain**. Review MAE ratios were 11.71× [9.42, 15.10] against Atomap and 1.76× [1.27, 2.37] against Atomap + fit. The lower bound against Atomap falls below 10×. Within-block response improved by 5.39×. The worst mean response error was 1.847 pm for the +10 pm within-block change on review0007.
- **Tradeoff**. Historical classical peaks and inversion-symmetric U-Net reproduced 6.702403 and 0.567244 on 100365 shared pairs. On all 122455 supplied pairs the symmetric fit achieved 0.698706 vs 1.016623 adaptive. Its ±5 gap response on the validation warp was 3.049 vs 4.847 adaptive. A fixed training template gave −0.007 in the archived replay. The warp informed development.
- **Sensitivity**. On the Gaussian test a −5/+5 gap change gave −4.994/+4.987 with the U-Net fit. Atomap averaged −4.992/+5.000 but had larger per-pair response errors. Multislice gave −4.916/+4.950 with the U-Net fit. One clean, thin idealization cannot establish transfer across materials or imaging conditions.

[Metrics](evidence/metrics.csv) include coverage, signed mean, population standard deviation and MAE for every stage and direction. [Response curves](evidence/curves.csv) use changes relative to the zero image. [Paired differences](evidence/contrasts.csv) use identical pairs. [Response figure](evidence/response.png) shows bias in the measured change.

## Replay

The [independent scorer summary](evidence/audit/summary.csv) and [paired comparisons by direction](evidence/audit/contrasts.csv) come from the separate review pass. The complete M4 replay reproduced all seven model checkpoints. Two regenerated pixels caused small changes in the result tables. See [replay checks and stress tests](#replay-checks-and-frozen-stress-tests) for the numerical comparison.

From this directory use Python 3.12 with the versions in [requirements.txt](requirements.txt) on Apple Silicon. Use separate Python environments for [Atomap](atomap_control/requirements.txt) and optional [abTEM](synthetic/ab-requirements.txt). The supplied folder must contain recipe.json, meta.csv, labels.csv and images/. Use absolute paths and a new output directory outside Git.

```sh
export D=/absolute/path/to/N1000_clean10_low0_high90
export R=/absolute/path/to/new-run
export PY=/absolute/path/to/torch-env/bin/python3
export ATOMPY=/absolute/path/to/atomap-env/bin/python3
# Set ABPY to the abTEM Python executable to include multislice.
bash run.sh
```

[run.sh](run.sh) regenerates the data locally. The recorded Gaussian sets were produced with NumPy 1.26.4 on Karla CPUs. Rerendering with NumPy 2.5.5 changed five training pixels by up to 5.96e−8. The recorded training used the hash-verified Karla version. Hardware and library changes can alter optimization. [Model hashes](evidence/models.sha256) identify the original checkpoints. No images or weights are included.

For an existing run, use `python3 compare.py "$R" test "$R/results/recheck" v0_37` and `python3 test_metrology.py "$R/simulation/test"`. Run `python3 test_metrology.py` and `python3 test_physics.py` for nine checks without the dataset. [audit.py](audit.py) independently matches with a nearest-neighbor tree and reconstructs bonds from integer atom indices. The last command in run.sh shows its arguments. The Hillclimb 0.8.2 local verifier accepts cached coordinates.

```sh
"$PY" verify.py "$R/check" "$R/simulation/test" "$R/atomap/test.csv"
cd "$R/check"
hillclimb verify metrology --repeat 3
printf "csv_path='%s'\n" "$R/unet/test/v0_37/adaptive.csv" > "$R/check/candidate.py"
hillclimb verify metrology --solution "$R/check/candidate.py"
```

## Splits and controls

- The supplied frames all share one crystal. Train 0–179, validate 180–199, historical report 200–999. TIFF intensity and pixel size are the detector inputs. Zero-based pixel centers use x as column and y as row. Never add the display offset of 0.5.
- The warp interpolates validation pixels along the layer normal. Layer L moves by (3 − L) × delta / 4 pm. This holds the repeat fixed and changes each internal spacing by −delta / 4. The response diagnostic takes half the difference between signed measurements.
- The Gaussian renderer varies projected spacings, pitch, orientation, blur and noise. It splits geometry seeds before rendering. All synthetic geometries share a beta-like motif. Each signed family shares its noise variates. Move the gap only, all four internal intervals together, or the in-plane pitch before rendering at 0 and ±1/2/5/10/20 pm. The normal repeat changes by delta, four times delta or zero respectively. Development has eight geometries. Test and review have disjoint IDs, geometries and noise seeds. These are variations of a single generator.
- The optional multislice control builds an idealized periodic cell with assumed 2 and 6 Å depth planes. Each gap change precedes construction of the potential. Two 4 Å slices, 200 keV, 22 mrad probe, 55–100 mrad annulus, no thermal motion or added noise, 0.4 Å Gaussian blur. Periodic sampling and rotation follow simulation. No source CIF was available.
- V0 uses 500 MPS steps, batch four, 0.4 Å Gaussian target, AdamW and four inference flips. V1 replaces half each batch with random spots. V2 uses a mixed pool of 64 training warps and 64 samples from 1792 newly rendered training frames. V3 adds three site channels. V4 adds a differentiable patch moment loss. All five trained with seed 37. After fitting, all development scores lay between 0.17397 and 0.17480. The rule logged after V0–V2 retained V0 unless improvement reached 0.01 pm without lost coverage and passed the warp target. Final settings froze before test release. Only V0 repeated across seeds. The main fit imposes no inversion symmetry. Straight, repeated layers can still suppress local defects.
- Atomap 0.4.2 uses a difference of Gaussian smooths at 3.1 and 5 px, separation 6 px, threshold 0.16, centroid and rotational Gaussian fit with 40% nearest-neighbor mask. Settings selected on supplied validation only. One supplied fit fell back to the Atomap centroid.

## Reading the outputs

`unet/<split>/<model>/*.csv` and `atomap/<split>.csv` contain image_id,x_px,y_px. Labels provide reference axes only for scoring. One-to-one assignment within 0.5 Å uses all labels, then excludes a 0.8 Å margin from column counts and pair endpoints. Distances are absolute projections onto the layer axis or its normal. Errors are predicted minus true. Match same-row neighbors, successive rows within a block and L5 to the next L1. The synthetic pitch window spans 3.0–3.8 Å to include ±20 pm. The historical comparison retains 32–37 px.

`results/<split>/distances.csv.gz` stores pair IDs and distances. Empty entries are missing detections. In metrics, common means all panel members found both ends. Own uses the method's own coverage. The separate ranking penalty charges 100 pm per missing pair and extra column over all eligible pairs. Curves intersect zero and signed frames by stable endpoint IDs, then weight geometries equally. Confidence intervals resample all frames of each geometry together 2000 times with seed 42. A single geometry has no interval. The review audit separately uses 20000 draws.

## Replay checks and frozen stress tests

Use the environments above. Keep the original seed-37 V0 weights for stress tests. Each experiment takes a fresh output directory. Set `MPLCONFIGDIR` and `NUMBA_CACHE_DIR` externally to keep caches in scratch. The Atomap wrapper now honors these locations.

```sh
"$PY" test_replay.py
here=$PWD
(cd "$R" && shasum -a 256 -c "$here/evidence/replay_m4.sha256")
bash stress.sh "$R/thin_stress" "$R/unet/v0_37.npz"
"$PY" local_shift.py "$R/local_stress" "$R/unet/v0_37.npz" "$ATOMPY"
"$PY" test_local_shift.py "$R/local_stress"
```

The uninterrupted M4 run completed in 41 min 27 s including the optional multislice control. The [M4 checksums](evidence/replay_m4.sha256) cover seven weights, three compact tables and eight full metric files. All weights matched the original freeze byte for byte.

For a separate comparison against the earlier Karla-rendered freeze, run `"$PY" check_replay.py "$R"`. This strict check returned 1 on M4. All row identities and counts matched. Of 2,642 aggregate rows, 80 test or seed rows differ and 59 fields exceed 1e-8. The largest rounded value difference is 1.30e-7. See the [full comparison](evidence/replay_diff.txt). Pass `--without-multislice` only for an intentional replay without abTEM.

Two test images changed by one pixel each, with maximum intensity difference 3.73e-9. Only those images had coordinate differences. The primary common MAE changed by 8.33e-13 pm. In a separate diagnostic, recomputing the two affected four-image batches with the original pixels restored all 17 coordinate files exactly. Scoring with the original labels also restored all nine unrounded test and seed CSVs byte for byte.

**Isolated shift.** Twelve fresh Gaussian geometries each move just one central outer Se column before rendering. The targeted gap changes by ±7 pm. Each triplet is clean or uses one shared noise field. The latter isolates response and understates uncertainty between independent exposures. All eight stages found all 48 changed pairs. Across all 10,998 bonds, pooled U-Net MAE was 0.174 pm vs pooled Atomap 0.304 pm. At the changed bond, pooling recovered just 0.400 and 0.401 pm respectively on noisy frames. Before pooling, the same local fits recovered 6.941 and 6.973 pm. This is a counterexample to interpreting field accuracy as sensitivity to local defects. The independent check identifies the moving column from coordinate differences and its nearest L1 neighbor. [Changed pair results](evidence/stress_local.csv) give the mean response after aligning signs and the response MAE with geometry bootstrap intervals.

**New periodic spacings.** Each seed defines pitch, five spacings, in-plane orientation, origin, blur and two assumed depths per row near 2 and 6 Å. The simulator rebuilds the abTEM potential at 0 and ±3/7 pm on each of three axes, using the same probe and detector as the earlier multislice control. Changes precede scattering. Each geometry has 13 distinct fields with its clean zero repeated for all three families. The counts panel applies independent horizontal scan-line jitter, Poisson counts, read and row noise to each exposure. Blur, jitter and dose ranges follow the supplied recipe. The assumed intensity scale maps percentiles to 0.031 and 0.181 using high-noise training frames 0–179. This rescaling is a count proxy. The thin cell lacks validated depths, thermal motion and an alpha structure. All uncertainty intervals group by geometry.

Ten new geometries (seeds 720000–720009) gave the following common-pair MAE in pm. The final column is the paired U-Net minus Atomap + fit difference, with 95% intervals from 2,000 geometry resamples.

| abTEM panel | Shared / eligible | Atomap | Atomap + fit | U-Net + fit | Difference |
|---|---:|---:|---:|---:|---:|
| Clean | 23,039 / 23,060 | 2.256 | 0.571 | 0.373 | −0.198 [−0.365, −0.036] |
| Independent counts proxy | 23,060 / 23,060 | 3.268 | 0.750 | 0.559 | −0.191 [−0.317, −0.081] |

The frozen U-Net fit had zero misses and extras on both panels. Atomap + fit had one extra on each. All 120 nonzero changes per panel had the correct mean direction for the U-Net fit. It got 0 of 6,083 individual signs wrong on clean data and 17 of 6,092 wrong with independent noise. For Atomap + fit the counts were 2 and 51.

Response MAE averages the absolute error of the measured change relative to zero, first by pair within each signed case and then equally across cases. It was 0.081 vs 0.136 pm on clean data and 0.754 vs 0.901 pm with noise. On noisy data the 95% interval for this difference included zero [−0.326, +0.017] in the independent 20,000-resample audit. The periodic U-Net intermediate had smaller noisy response error (0.435 pm) and larger absolute spacing MAE (0.940 pm). The frozen selection did not change.

See [all methods and coverage](evidence/stress_metrics.csv), [paired differences](evidence/stress_contrasts.csv) and [signed curves](evidence/stress_curves.csv). The local panel uses the seven original methods plus the unpooled Atomap fit. Its individual shifted pair is evaluated separately.
