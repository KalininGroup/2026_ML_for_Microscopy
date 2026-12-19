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

