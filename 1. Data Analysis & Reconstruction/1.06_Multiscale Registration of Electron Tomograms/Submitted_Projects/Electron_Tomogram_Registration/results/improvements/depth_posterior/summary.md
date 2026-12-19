# Depth posterior

curve: j_ov; temperature T = 1.0 (smallest with >= 90% coverage of the
raw / deconvolved depths of the reliable tomograms by the IsoNet 90% interval)

```
    T  coverage  n
 0.25     0.875 16
 0.50     0.875 16
 1.00     1.000 16
 2.00     1.000 16
 4.00     1.000 16
 8.00     1.000 16
16.00     1.000 16
```

```
 ts      label  z_fit_vox   ci90_nm  ci90_width_nm  p_within_8nm                                           modes raw_deconv_z
001  uncertain       7.28  24 to 34          10.00          0.98                                  z 7.0 (p 0.99)     7.3, 7.3
002  uncertain       3.66   4 to 22          18.00          0.85                                  z 3.5 (p 0.89)     4.1, 3.9
003   reliable      11.69  38 to 54          16.00          0.87                                 z 11.5 (p 0.92)   11.3, 11.7
004   reliable      25.74  8 to 104          96.00          0.13                 z 3.5 (p 0.80); z 25.5 (p 0.13)   25.8, 25.8
005  uncertain       2.06  -8 to 76          84.00          0.73                 z 2.0 (p 0.75); z 18.5 (p 0.05)     2.0, 2.0
006 unreliable       8.04 -22 to 28          50.00          0.11 z 1.5 (p 0.39); z -3.5 (p 0.32); z 6.0 (p 0.20)     2.0, 8.0
007   reliable       7.22  26 to 30           4.00          1.00                                  z 7.0 (p 1.00)     7.1, 6.9
008 unreliable       1.96 -16 to -6          10.00          0.00                                 z -3.0 (p 0.98)     2.0, 2.0
009   reliable      20.41  74 to 88          14.00          0.91                                 z 20.5 (p 0.92)   19.7, 20.4
010  uncertain       7.02  18 to 80          62.00          0.36                 z 19.0 (p 0.44); z 7.0 (p 0.38)     4.7, 4.0
011   reliable      16.69  56 to 76          20.00          0.85                                 z 16.5 (p 0.88)   16.7, 16.7
012   reliable      14.99  50 to 68          18.00          0.85                                 z 15.0 (p 0.88)   15.0, 15.1
013   reliable      17.38  62 to 76          14.00          0.92                                 z 17.5 (p 0.94)   17.5, 17.5
015   reliable       7.02  26 to 30           4.00          1.00                                  z 7.0 (p 1.00)     6.9, 6.9
```
