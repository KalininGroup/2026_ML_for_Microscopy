# ReIndexED run report

Cell a = 11.429, b = 6.597, c = 11.395 Å, β = 95.75° (only the metric is used). Merge symmetry: metric. Lorentz-precession correction: on.

## Pseudo-symmetry found from the metric

- (h,k,l) -> (l,-k,h): metric distortion 0.0026, spots move at most 0.50 px

## Frames

| total | kept by Quality Gate | indexed | A/B decided | left out of merge |
|---|---|---|---|---|
| 664 | 589 | 573 | 573 | 29 |

## Indexing

- median position rms: 0.98 px
- median fraction of spots indexed: 0.56
- median chance-corrected score: 0.55
- global detector scale: 1.0006 (MAD 0.0139, 356 frames)

## Ambiguity resolution

- frames compared: 573, flipped to P h: 270
- median margin z(chosen) − z(other): 2.01
- median bootstrap stability: 0.97
- global labelling from geometry: Δχ² = 133.4 (kept); overruled by the c-glide absences (see Merged data)

## Merged data

- 129027 observations from 544 frames → 2457 unique reflections, mean multiplicity 52.51
- CC½ 0.682 ± 0.172, completeness 100.0 % to 0.73 Å, I/σ per merged reflection: median 1.0, mean 2.0
- global a/c setting from the c-glide absences: in 61 of 94 reflection pairs related by P, the member that must be absent (h0l with odd l) is the weaker one (mean I 2.7 vs 38.5; signed-rank z = 4.3). Every frame was relabelled (z before -4.3), overruling the geometric choice above, which rests on the 0.3 % a/c length difference that the measured pattern ellipticity can mask
- theta check of the reflection list: relative deficit 8.3e-11

| d (Å) | CC½ |
|---|---|
| 11.36 – 1.51 | 0.728 |
| 1.51 – 1.18 | 0.451 |
| 1.18 – 1.03 | 0.098 |
| 1.03 – 0.93 | 0.116 |
| 0.93 – 0.86 | 0.055 |
| 0.86 – 0.81 | -0.008 |
| 0.81 – 0.77 | 0.081 |
| 0.77 – 0.73 | 0.062 |

> Scaling and merging were repeated from `frames.csv` and `unmerged.csv` (`reindexed remerge`), keeping the run's A/B decisions and exclusions. The acquisition feedback below is kept from the original run; its crystal directions [uvw] were computed in each frame's geometric labelling, before the A/B decisions, so the named preferred axis is approximate (the Bingham test is unaffected: mixing labellings can only weaken a preferred orientation).

## Acquisition feedback for the microscope

Measured from this run's frames with the cell metric only. See `feedback.png`.

1. Signal: integrating at predicted positions gives 3.0× the reflections the spot finder sees (40 vs 13 per frame, I/σ > 3). For weak reflections, Poisson profile fitting reaches the precision of summation integration with about 44% of the electron dose (dose-equivalent gain 2.3×, from the error model): less beam damage for a beam-sensitive organic crystal.
2. Distortion: the pattern is elliptical by 0.59 ± 0.08 % (major axis 108° from x). Correct the projector/intermediate-lens astigmatism or calibrate it; correcting it in software lowers spot residuals from 1.00 to 0.99 px (cross-validated).
3. Beam position: the direct beam moves up to 97 px between frames (typical offset 58 px). In serial ED this usually means the descan does not fully compensate the beam shift. ReIndexED refines the centre per frame, but a better descan keeps more of the pattern on the detector. There is also a slow drift of 15 px over the run.
4. Preferred orientation: 24% of frames look down within 30° of [-3 2 -1] (random: 13%; Bingham test p = 8.4e-18). The crystals lie flat on the grid, so reflections along that axis are missing. Tilt the stage or change the support to fill the missing wedge.
5. Precession: with these same crystal orientations, raising the semi-angle from 1° to 1.5° would sweep 2.4× the reflections per frame (271 → 639) and extend fully precessed data from 0.73 to 0.49 Å. Two frames would share 41 reflections instead of 18, which is what each A/B decision feeds on. The added reflections are mostly weak, high-resolution ones; the practical limit is the alignment of the precession pivot point.
6. Frames needed: completeness levels off at about 100% with this orientation spread; about 37 merged frames reach 90 %.

| Quantity | Value |
|---|---|
| Hit rate (indexable frames) | 89% of 664 |
| Usable reflections per frame (I/σ > 3) | 40 vs 13 found by spot finding |
| Dose-equivalent gain, weak reflections | 2.26× (profile fitting vs summation integration) |
| Camera constant | 0.005834 Å⁻¹/px (+0.06 ± 0.09 % vs nominal) |
| Direct-beam position | median (250.9, 249.7) px, typical offset 57.7 px, max 97 px |
| Ellipticity of the pattern | 0.59 ± 0.08 % at 108° (significant, 522 frames) |
| Frames within 2° of a zone axis | 6% |
| Preferred orientation | 24% of beams within 30° of [-3 2 -1] (random 13%); uniformity p = 8.4e-18, 573 frames |

Same orientations at other precession semi-angles:

| Semi-angle | Reflections per frame | Shared by two frames | d_min of fully precessed data |
|---|---|---|---|
| 0.5° | 42 | 3 | 1.47 Å |
| 1° (current) | 271 | 18 | 0.73 Å |
| 1.5° | 639 | 41 | 0.49 Å |
| 2° | 804 | 55 | 0.47 Å |
| 2.5° | 960 | 70 | 0.47 Å |
| 3° | 1111 | 87 | 0.47 Å |

## Flagged frames

| frame | flags | excluded |
|---|---|---|
| 1765270321717_0-th0_raw | zone-axis-dynamical;low-margin-AB |  |
| 1765270400569_0-th0_raw | zone-axis-dynamical |  |
| 1765270410071_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765270446189_0-th0_raw | low-margin-AB |  |
| 1765270555709_0-th0_raw | weak-indexing |  |
| 1765270595111_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765270639673_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB;rank-disagrees | unstable A/B decision (bootstrap 0.49) |
| 1765270653785_0-th0_raw | low-margin-AB |  |
| 1765270659293_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees | unstable A/B decision (bootstrap 0.58) |
| 1765270665497_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.56) |
| 1765270716419_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765270734335_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765270796095_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.59) |
| 1765270802073_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765270846535_0-th0_raw | low-margin-AB |  |
| 1765270853209_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765270949635_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765270956535_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765270961907_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765270967429_0-th0_raw | zone-axis-dynamical |  |
| 1765270978839_0-th0_raw | zone-axis-dynamical |  |
| 1765271037355_0-th0_raw | zone-axis-dynamical |  |
| 1765271055317_0-th0_raw | low-margin-AB |  |
| 1765271069595_0-th0_raw | low-margin-AB |  |
| 1765271127551_0-th0_raw | low-margin-AB |  |
| 1765271133507_0-th0_raw | low-margin-AB |  |
| 1765271139469_0-th0_raw | low-margin-AB |  |
| 1765271145856_0-th0_raw | low-margin-AB |  |
| 1765271151029_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765271156451_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765271162605_0-th0_raw | zone-axis-dynamical |  |
| 1765271169157_0-th0_raw | zone-axis-dynamical;unstable-AB;low-margin-AB |  |
| 1765271174805_0-th0_raw | low-margin-AB |  |
| 1765271182407_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765271189291_0-th0_raw | zone-axis-dynamical;low-margin-AB;rank-disagrees |  |
| 1765271259153_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765271264453_0-th0_raw | zone-axis-dynamical;low-margin-AB |  |
| 1765271269427_0-th0_raw | rank-disagrees |  |
| 1765271346004_0-th0_raw | weak-indexing |  |
| 1765271351713_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765271369013_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765271391221_0-th0_raw | zone-axis-dynamical |  |
| 1765271397883_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.59) |
| 1765271466933_0-th0_raw | low-margin-AB |  |
| 1765271500629_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765271595109_0-th0_raw | low-margin-AB |  |
| 1765271746482_0-th0_raw | zone-axis-dynamical |  |
| 1765271763429_0-th0_raw | low-margin-AB |  |
| 1765271770393_0-th0_raw | low-margin-AB |  |
| 1765271776291_0-th0_raw | rank-disagrees |  |
| 1765271821618_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765271847764_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765271866769_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.56) |
| 1765271872877_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765271878117_0-th0_raw | low-margin-AB |  |
| 1765271882999_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765271891145_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765271897325_0-th0_raw | low-margin-AB |  |
| 1765271902959_0-th0_raw | low-margin-AB |  |
| 1765271998442_0-th0_raw | low-margin-AB |  |
| 1765272003362_0-th0_raw | low-margin-AB |  |
| 1765272009655_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765272015017_0-th0_raw | zone-axis-dynamical |  |
| 1765272021433_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765272028393_0-th0_raw | low-margin-AB |  |
| 1765272064202_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765272076529_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765272082959_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765272089916_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765272096033_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765272172701_0-th0_raw | weak-indexing |  |
| 1765272261297_0-th0_raw | rank-disagrees |  |
| 1765272279370_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765272329033_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765272338773_0-th0_raw | low-margin-AB |  |
| 1765272409310_0-th0_raw | weak-indexing;low-margin-AB;rank-disagrees |  |
| 1765272420224_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765272431054_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765272872394_0-th0_raw | zone-axis-dynamical |  |
| 1765272898714_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765272917310_0-th0_raw | weak-indexing;low-margin-AB;rank-disagrees |  |
| 1765272943280_0-th0_raw | zone-axis-dynamical;unstable-AB;low-margin-AB |  |
| 1765273105498_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765273115050_0-th0_raw | weak-indexing |  |
| 1765273123408_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765273152628_0-th0_raw | low-margin-AB |  |
| 1765273204685_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765273346592_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765273409706_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765273528720_0-th0_raw | zone-axis-dynamical |  |
| 1765273533396_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765273538036_0-th0_raw | low-margin-AB |  |
| 1765273548758_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765273553610_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765273583476_0-th0_raw | low-margin-AB |  |
| 1765273594234_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765273614344_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765273663858_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765273675468_0-th0_raw | low-margin-AB |  |
| 1765273687896_0-th0_raw | zone-axis-dynamical |  |
| 1765273698872_0-th0_raw | zone-axis-dynamical;low-margin-AB |  |
| 1765273725378_0-th0_raw | low-margin-AB |  |
| 1765273730750_0-th0_raw | low-margin-AB |  |
| 1765273735284_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees | unstable A/B decision (bootstrap 0.58) |
| 1765273764018_0-th0_raw | rank-disagrees |  |
| 1765273770342_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765273819218_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765273839102_0-th0_raw | low-margin-AB |  |
| 1765273848866_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.59) |
| 1765273860250_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765273875684_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765273887800_0-th0_raw | low-margin-AB |  |
| 1765273892676_0-th0_raw | low-margin-AB |  |
| 1765273907728_0-th0_raw | low-margin-AB |  |
| 1765273953252_0-th0_raw | low-margin-AB |  |
| 1765273958282_0-th0_raw | zone-axis-dynamical;low-margin-AB |  |
| 1765273977478_0-th0_raw | low-margin-AB |  |
| 1765273982890_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.56) |
| 1765274002404_0-th0_raw | rank-disagrees |  |
| 1765274013652_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274024522_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274049938_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765274066668_0-th0_raw | low-margin-AB |  |
| 1765274075686_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274090272_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.58) |
| 1765274121412_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765274131350_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274136276_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765274141688_0-th0_raw | low-margin-AB |  |
| 1765274146102_0-th0_raw | low-margin-AB |  |
| 1765274157920_0-th0_raw | low-margin-AB |  |
| 1765274167610_0-th0_raw | low-margin-AB |  |
| 1765274173012_0-th0_raw | zone-axis-dynamical |  |
| 1765274189244_0-th0_raw | low-margin-AB |  |
| 1765274197560_0-th0_raw | low-margin-AB |  |
| 1765274209030_0-th0_raw | low-margin-AB |  |
| 1765274232818_0-th0_raw | low-margin-AB |  |
| 1765274239466_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees | unstable A/B decision (bootstrap 0.47) |
| 1765274250152_0-th0_raw | low-margin-AB |  |
| 1765274302606_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274312910_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765274346930_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765274352498_0-th0_raw | weak-indexing |  |
| 1765274357356_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765274385254_0-th0_raw | low-margin-AB |  |
| 1765274394882_0-th0_raw | low-margin-AB |  |
| 1765274401776_0-th0_raw | weak-indexing |  |
| 1765274406458_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274412116_0-th0_raw | weak-indexing;unstable-AB;low-margin-AB |  |
| 1765274417866_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274424858_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274451338_0-th0_raw | low-margin-AB |  |
| 1765274455594_0-th0_raw | zone-axis-dynamical |  |
| 1765274477670_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274494120_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274500238_0-th0_raw | low-margin-AB |  |
| 1765274541754_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274554544_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274560698_0-th0_raw | low-margin-AB |  |
| 1765274565662_0-th0_raw | low-margin-AB |  |
| 1765274594642_0-th0_raw | low-margin-AB |  |
| 1765274610092_0-th0_raw | zone-axis-dynamical |  |
| 1765274622580_0-th0_raw | low-margin-AB |  |
| 1765274628074_0-th0_raw | low-margin-AB |  |
| 1765274632648_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274645268_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274670754_0-th0_raw | zone-axis-dynamical |  |
| 1765274682298_0-th0_raw | low-margin-AB |  |
| 1765274687192_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274716834_0-th0_raw | low-margin-AB |  |
| 1765274722236_0-th0_raw | low-margin-AB |  |
| 1765274734362_0-th0_raw | low-margin-AB |  |
| 1765274742148_0-th0_raw | low-margin-AB |  |
| 1765274747404_0-th0_raw | zone-axis-dynamical |  |
| 1765274752782_0-th0_raw | low-margin-AB |  |
| 1765274797134_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees | unstable A/B decision (bootstrap 0.55) |
| 1765274802380_0-th0_raw | low-margin-AB;rank-disagrees |  |
| 1765274818620_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.54) |
| 1765274828522_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274839054_0-th0_raw | low-margin-AB |  |
| 1765274844668_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274851584_0-th0_raw | unstable-AB;low-margin-AB | unstable A/B decision (bootstrap 0.58) |
| 1765274857706_0-th0_raw | low-margin-AB |  |
| 1765274863072_0-th0_raw | low-margin-AB |  |
| 1765274875098_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765274880616_0-th0_raw | zone-axis-dynamical;unstable-AB;low-margin-AB |  |
| 1765274886788_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765274902062_0-th0_raw | weak-indexing |  |
| 1765274920926_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765274927559_0-th0_raw | low-margin-AB |  |
| 1765274934488_0-th0_raw | weak-indexing |  |
| 1765274947966_0-th0_raw | low-margin-AB |  |
| 1765274984014_0-th0_raw | low-margin-AB |  |
| 1765274989712_0-th0_raw | low-margin-AB |  |
| 1765275043262_0-th0_raw | unstable-AB;low-margin-AB;rank-disagrees |  |
| 1765275053632_0-th0_raw | unstable-AB;low-margin-AB |  |
| 1765275060330_0-th0_raw | low-margin-AB |  |
| 1765275066968_0-th0_raw | low-margin-AB |  |
| 1765275072690_0-th0_raw | weak-indexing;low-margin-AB |  |
| 1765275083524_0-th0_raw | rank-disagrees |  |

Flags: `zone-axis-dynamical` beam within 2° of a low-index zone (down-weighted); `unstable-AB` bootstrap agreement below 0.8; `low-margin-AB` margin below 2 (about 95 %); `small-overlap` fewer than 20 reflections shared with the reference; `rank-disagrees` Spearman prefers the other indexing; `weak-indexing` chance-corrected score below 0.3.
