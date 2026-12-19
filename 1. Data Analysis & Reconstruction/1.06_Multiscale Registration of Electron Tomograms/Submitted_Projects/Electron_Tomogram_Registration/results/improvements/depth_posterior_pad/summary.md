# Depth posterior

curve: j_pad; temperature T = 4.0 (smallest with >= 90% coverage of the
raw / deconvolved depths of the reliable tomograms by the IsoNet 90% interval)

```
    T  coverage  n
 0.25     0.750 16
 0.50     0.750 16
 1.00     0.750 16
 2.00     0.875 16
 4.00     1.000 16
 8.00     1.000 16
16.00     1.000 16
```

```
 ts      label  z_fit_vox   ci90_nm  ci90_width_nm  p_within_8nm                                            modes raw_deconv_z
001  uncertain       7.28 16 to 106          90.00          0.42                                   z 8.5 (p 0.55)     7.3, 7.3
002  uncertain       3.66  2 to 120         118.00          0.16                                   z 6.5 (p 0.25)     4.1, 3.9
003   reliable      11.69  30 to 64          34.00          0.61                                  z 11.5 (p 0.67)   11.3, 11.7
004   reliable      25.74 34 to 114          80.00          0.69                  z 25.5 (p 0.72); z 9.5 (p 0.13)   25.8, 25.8
005  uncertain       2.06  30 to 96          66.00          0.01 z 18.5 (p 0.36); z 13.5 (p 0.27); z 9.5 (p 0.17)     2.0, 2.0
006 unreliable       8.04 28 to 106          78.00          0.13                                  z 12.0 (p 0.33)     2.0, 8.0
007   reliable       7.22  28 to 44          16.00          0.63                                   z 9.0 (p 0.91)     7.1, 6.9
008 unreliable       1.96  22 to 74          52.00          0.01                                  z 10.5 (p 0.46)     2.0, 2.0
009   reliable      20.41  34 to 96          62.00          0.43                 z 20.5 (p 0.46); z 10.5 (p 0.15)   19.7, 20.4
010  uncertain       7.02  28 to 94          66.00          0.10                 z 19.0 (p 0.35); z 10.0 (p 0.19)     4.7, 4.0
011   reliable      16.69  24 to 98          74.00          0.41                                  z 16.5 (p 0.45)   16.7, 16.7
012   reliable      14.99  36 to 78          42.00          0.49                                  z 15.0 (p 0.54)   15.0, 15.1
013   reliable      17.38  36 to 96          60.00          0.47                                  z 17.5 (p 0.51)   17.5, 17.5
015   reliable       7.02  26 to 38          12.00          0.89                                   z 7.5 (p 0.94)     6.9, 6.9
```
