# Depth-bottleneck variants

## 1, 3, 7: joint-fit variants vs the current pipeline

```
variant                          final: + partial outside 0.5 + multi-slab 2.5D + physics transfer + 3D MIND + specimen mask + patch-robust NCC
labels (rel/unc/unrel)                                  9/3/2            10/3/1             10/3/1     8/5/1           9/4/1              9/4/1
reliable cross-rec median nm                             1.55              1.62               1.96      2.44            2.46               0.96
reliable cross-rec max nm                                3.78             10.35               8.01     50.82             6.5               1.77
placed 12 cross-rec median nm                            2.06              2.05               2.26      3.57            2.61               1.26
uncertain-4 stability median nm                          4.72               3.7               4.23       4.0            5.21               4.74
raw labels                                             11/2/1            11/2/1             11/1/2     8/5/1          10/3/1             11/1/2
deconv labels                                           9/4/1            10/3/1              9/4/1    10/3/1           8/5/1             10/3/1
synthetic within 4 nm                                   23/24             23/24              23/24     23/24           24/24              23/24
synthetic median error nm                                0.86              0.85               1.07      1.33            1.04               0.84
synthetic reliable max error nm                          2.37              2.37               3.37      3.53            2.96               2.33
synthetic labels (rel/unc/unrel)                       22/1/1            22/1/1             22/1/1    22/1/1          23/1/0             22/1/1
null labels (rel/unc/unrel)                            0/0/28            0/0/28             0/0/28    0/0/28          0/0/28             0/0/28
minutes per tomogram                                     7.67              6.28               6.93      22.2            9.61               6.07
```

Adoption rule (decided before the runs):

- **final: + partial outside 0.5**: PASSES (all checks met); labels 9/3/2
- **+ multi-slab 2.5D**: fails (reliable cross-rec max <= 4 nm); labels 10/3/1
- **+ physics transfer**: fails (reliable cross-rec max <= 4 nm, synthetic reliable max <= baseline (2.37 nm)); labels 10/3/1
- **+ 3D MIND**: fails (reliable cross-rec max <= 4 nm, synthetic reliable max <= baseline (2.37 nm)); labels 8/5/1
- **+ specimen mask**: fails (reliable cross-rec max <= 4 nm, synthetic reliable max <= baseline (2.37 nm)); labels 9/4/1
- **+ patch-robust NCC**: PASSES (all checks met); labels 9/4/1

Labels per tomogram:

```
variant   + 3D MIND + multi-slab 2.5D + patch-robust NCC + physics transfer + specimen mask final: + partial outside 0.5
ts                                                                                                                      
001        reliable          reliable           reliable           reliable       uncertain                     reliable
002       uncertain         uncertain          uncertain          uncertain        reliable                    uncertain
003        reliable          reliable           reliable           reliable        reliable                     reliable
004        reliable          reliable           reliable           reliable        reliable                     reliable
005       uncertain          reliable          uncertain           reliable       uncertain                    uncertain
006       uncertain         uncertain          uncertain          uncertain       uncertain                   unreliable
007       uncertain          reliable           reliable           reliable        reliable                     reliable
008      unreliable        unreliable         unreliable         unreliable      unreliable                   unreliable
009        reliable          reliable           reliable           reliable        reliable                     reliable
010        reliable         uncertain          uncertain          uncertain       uncertain                    uncertain
011        reliable          reliable           reliable           reliable        reliable                     reliable
012       uncertain          reliable           reliable           reliable        reliable                     reliable
013        reliable          reliable           reliable           reliable        reliable                     reliable
015        reliable          reliable           reliable           reliable        reliable                     reliable
```

Stability (nm) per tomogram:

```
variant  + 3D MIND  + multi-slab 2.5D  + patch-robust NCC  + physics transfer  + specimen mask  final: + partial outside 0.5
ts                                                                                                                          
001            0.5                0.8                 1.0                 4.0              5.4                           1.1
002            7.5                5.6                 4.3                 4.5              3.4                           4.9
003            0.7                0.0                 0.0                 0.0              0.1                           0.0
004            0.0                3.0                 2.0                 0.0              2.3                           1.5
005           34.8                1.8                 5.1                 0.0              5.0                           4.5
006            0.6                2.2                 2.3                 0.9              0.6                           7.8
007            5.0                3.1                 3.7                 2.9              2.9                           3.7
008           15.2                4.0                 6.4                 6.7              6.7                           5.7
009            0.0                0.0                 0.0                 2.3              0.4                           0.0
010            0.0               21.6                25.5                23.7             23.3                          23.1
011            0.0                0.0                 0.0                 0.0              0.0                           0.0
012           23.9                0.0                 0.0                 0.0              1.3                           0.0
013            1.7                0.0                 0.0                 0.0              0.1                           0.0
015            1.1                3.1                 3.7                 3.7              3.9                           3.4
```


## Depth posterior of the final placements (two-peak test)

# Depth posterior

curve: j_pad; temperature T = 0.5 (smallest with >= 90% coverage of the
raw / deconvolved depths of the reliable tomograms by the IsoNet 90% interval)

```
    T  coverage  n
 0.25  0.888889 18
 0.50  1.000000 18
 1.00  1.000000 18
 2.00  1.000000 18
 4.00  1.000000 18
 8.00  1.000000 18
16.00  1.000000 18
```

```
 ts      label  z_fit_vox    ci90_nm  ci90_width_nm  p_within_8nm           modes raw_deconv_z
001   reliable       9.46   38 to 42           4.00          1.00  z 9.5 (p 1.00)     9.4, 9.5
002  uncertain       7.16   28 to 40          12.00          0.77  z 8.0 (p 0.94)     7.2, 7.8
003   reliable      11.69   42 to 52          10.00          0.99 z 11.5 (p 1.00)   11.3, 11.7
004   reliable      25.74 100 to 104           4.00          1.00 z 25.5 (p 1.00)   25.8, 25.8
005  uncertain      17.37   60 to 76          16.00          0.90 z 17.5 (p 0.91)   17.7, 18.8
006 unreliable      10.20   38 to 54          16.00          0.84 z 10.5 (p 0.88)     9.4, 9.3
007   reliable       9.04   36 to 40           4.00          1.00  z 9.5 (p 1.00)     9.2, 9.1
008 unreliable       8.62   38 to 42           4.00          0.97  z 9.5 (p 1.00)     9.0, 8.2
009   reliable      20.41   78 to 86           8.00          0.99 z 20.5 (p 0.99)   19.7, 20.4
010  uncertain      17.00   62 to 74          12.00          0.93 z 17.5 (p 0.93)   16.0, 12.0
011   reliable      16.69   62 to 70           8.00          0.99 z 16.5 (p 0.99)   16.7, 16.7
012   reliable      14.99   54 to 66          12.00          0.97 z 15.0 (p 0.98)   15.0, 15.1
013   reliable      17.38   66 to 74           8.00          0.99 z 17.5 (p 0.99)   17.5, 17.5
015   reliable       8.00   32 to 36           4.00          1.00  z 8.5 (p 1.00)     7.8, 7.8
```

## Joint registration across reconstructions (IsoNet + raw + deconvolved scored together)

```
          label final label  restart spread nm  to final isonet nm  to final raw nm  to final deconv nm  depth change vs final IsoNet nm
ts                                                                                                                                      
001    reliable    reliable                0.7                 1.3              0.3                 1.5                             -0.4
002    reliable   uncertain                3.8                 3.5              5.2                 4.0                              1.1
003    reliable    reliable                0.0                 0.2              3.4                 0.1                             -0.1
004    reliable    reliable                0.0                 0.5              0.3                 0.3                              0.1
005    reliable   uncertain                0.2                 7.3              5.7                 5.9                              3.4
006   uncertain  unreliable                1.8                 8.0              1.7                 1.7                             -2.7
007   uncertain    reliable                4.3                 0.3              0.9                 0.5                              0.1
008  unreliable  unreliable                7.4                 6.7              1.4                 6.7                              1.2
009    reliable    reliable                0.1                 3.7              1.0                 3.8                             -2.5
010    reliable   uncertain                0.0                 9.8              1.8                43.2                             -4.0
011    reliable    reliable                0.0                 0.6              0.9                 1.2                             -0.0
012    reliable    reliable                0.0                 0.4              0.3                 0.7                              0.3
013    reliable    reliable                0.1                 1.0              0.2                 0.6                              0.4
015    reliable    reliable                2.9                 1.9              0.1                 0.6                             -0.8
```

labels 11/2/1
(rel/unc/unrel). A joint fit agrees with itself across reconstructions by construction, so the cross-reconstruction rule cannot be applied; it is a candidate only if it stays within 4 nm of the final placement for every reliable tomogram and lowers the restart spread of the uncertain ones.

## Physics transfer fitted per tomogram (IsoNet run)

```
     blur xy vox  blur z vox  wedge tilt deg  fit cost
ts                                                    
001         0.62        0.53            70.0      0.72
002         0.64        0.49            70.0      0.94
003         0.66        0.51            70.0      0.86
004         0.65        0.58            70.0      0.77
005         0.61        0.61            70.0      0.71
006         0.63        0.64            70.0      0.69
007         0.64        0.62            70.0      0.79
008         0.58        0.59            80.0      0.91
009         0.59        0.58            80.0      0.89
010         0.65        0.58            70.0      0.79
011         0.66        0.54            70.0      0.79
012         0.63        0.62            70.0      0.71
013         0.64        0.59            70.0      0.75
015         0.64        0.50            70.0      0.89
```

## Multi-slab depth at the evidence winner (IsoNet run)

```
     slab start depth (vox)  final box top (vox)       label
ts                                                          
001                     2.0                  0.1    reliable
002                     0.0                 -2.2   uncertain
003                     4.0                  2.4    reliable
004                    16.0                 16.4    reliable
005                     8.0                  8.1    reliable
006                     0.0                  0.9   uncertain
007                     0.0                 -0.3    reliable
008                     0.0                 -0.7  unreliable
009                    12.0                 11.1    reliable
010                     0.0                  7.7   uncertain
011                     6.0                  7.4    reliable
012                     0.0                  5.7    reliable
013                    10.0                  8.1    reliable
015                     0.0                 -1.3    reliable
```

## What the archives hold besides tomograms

### HighMag: 5785 files, 12.3 GB

by extension: .mrc 5714, (none) 50, .json 6, .h5 5, .err 4, .out 3, .star 2, .txt 1

tilt-series related (14):

```
HighMag/warp_selected_tiltseries/G04_L15_ts_007.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_001.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_011.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_015.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_005.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_008.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_013.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_004.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_009.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_002.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_003.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_010.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_006.mrc
HighMag/warp_selected_tiltseries/G04_L15_ts_012.mrc
```

### LowMag: 19 files, 13.9 GB

by extension: (none) 6, .mrc 4, .err 4, .out 3, .star 1, .txt 1

tilt-series related (0):

```
```

### MediumMag: 751 files, 7.9 GB

by extension: .mrc 715, .h5 10, .json 9, (none) 7, .err 4, .out 3, .star 2, .txt 1

tilt-series related (0):

```
```

