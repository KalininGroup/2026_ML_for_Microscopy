# Overnight improvements: morning report

## 1, 3, 7: joint-fit variants vs the current pipeline

```
variant                          current (MIND + NGF)  + wedge + multistart + wedge + multistart + outside penalty + depth profile 0.5 + partial outside 0.25 + partial outside 0.5 + affine polish 2%
labels (rel/unc/unrel)                          8/4/2    9/3/2        9/4/1               10/2/2            10/3/1               7/5/2                  9/3/2                 9/3/2              5/8/1
reliable cross-rec median nm                     1.62     1.71         1.67                 2.27              1.82                2.44                   2.14                  1.55               4.13
reliable cross-rec max nm                        3.79    92.24        88.27                88.78             10.37                5.28                  10.35                  3.78                5.5
placed 12 cross-rec median nm                    2.46     2.42         1.92                 2.49              2.75                4.67                    2.9                  2.06               4.81
uncertain-4 stability median nm                 10.01     7.26         5.31                 2.82              2.54                 9.3                   5.75                  4.72              15.62
raw labels                                      7/6/1   11/1/2        8/4/2               10/3/1             9/3/2               7/5/2                  8/4/2                11/2/1              5/7/2
deconv labels                                   8/5/1    8/5/1       10/4/0                9/4/1            11/2/1               6/7/1                 10/4/0                 9/4/1              6/7/1
synthetic within 4 nm                           23/24    23/24        23/24                23/24             19/24               22/24                  23/24                 23/24              23/24
synthetic median error nm                        0.85     0.71         0.82                 0.74              1.09                0.96                   0.81                  0.86               1.15
synthetic reliable max error nm                  2.44     2.21         2.39                 2.49              4.83                4.95                   2.27                  2.37               3.09
synthetic labels (rel/unc/unrel)               22/1/1   22/1/1       22/2/0               22/1/1            20/3/1              21/1/2                 22/1/1                22/1/1             22/1/1
null labels (rel/unc/unrel)                    0/0/28  not run      not run              not run            0/0/28              0/0/28                 0/0/28                0/0/28             0/0/28
minutes per tomogram                             3.74     6.25        10.56                15.03              6.98                6.61                   5.56                  7.67              14.79
```

Adoption rule (decided before the runs):

- **current (MIND + NGF)**: PASSES (all checks met); labels 8/4/2
- **+ wedge**: fails (reliable cross-rec max <= 4 nm, 28/28 null unreliable); labels 9/3/2
- **+ multistart**: fails (reliable cross-rec max <= 4 nm, 28/28 null unreliable); labels 9/4/1
- **+ wedge + multistart**: fails (reliable cross-rec max <= 4 nm, 28/28 null unreliable); labels 10/2/2
- **+ outside penalty**: fails (reliable cross-rec max <= 4 nm, >= 23/24 synthetic within 4 nm, synthetic reliable max <= current (2.44 nm)); labels 10/3/1
- **+ depth profile 0.5**: fails (reliable cross-rec max <= 4 nm, >= 23/24 synthetic within 4 nm, synthetic reliable max <= current (2.44 nm)); labels 7/5/2
- **+ partial outside 0.25**: fails (reliable cross-rec max <= 4 nm); labels 9/3/2
- **+ partial outside 0.5**: PASSES (all checks met); labels 9/3/2
- **+ affine polish 2%**: fails (reliable cross-rec max <= 4 nm, synthetic reliable max <= current (2.44 nm)); labels 5/8/1

Labels per tomogram:

```
variant + affine polish 2% + depth profile 0.5 + multistart + outside penalty + partial outside 0.25 + partial outside 0.5     + wedge + wedge + multistart current (MIND + NGF)
ts                                                                                                                                                                              
001              uncertain           uncertain    uncertain          reliable              uncertain              reliable   uncertain            uncertain            uncertain
002              uncertain           uncertain    uncertain          reliable              uncertain             uncertain   uncertain            uncertain            uncertain
003               reliable            reliable     reliable          reliable               reliable              reliable    reliable             reliable             reliable
004              uncertain            reliable     reliable          reliable               reliable              reliable    reliable             reliable             reliable
005              uncertain           uncertain    uncertain          reliable               reliable             uncertain    reliable             reliable            uncertain
006              uncertain          unreliable    uncertain         uncertain             unreliable            unreliable  unreliable           unreliable           unreliable
007               reliable           uncertain     reliable          reliable               reliable              reliable    reliable             reliable             reliable
008             unreliable          unreliable   unreliable        unreliable             unreliable            unreliable  unreliable           unreliable           unreliable
009               reliable            reliable     reliable          reliable               reliable              reliable    reliable             reliable             reliable
010              uncertain           uncertain     reliable         uncertain              uncertain             uncertain    reliable             reliable            uncertain
011              uncertain            reliable     reliable          reliable               reliable              reliable    reliable             reliable             reliable
012              uncertain            reliable     reliable          reliable               reliable              reliable   uncertain             reliable             reliable
013               reliable            reliable     reliable          reliable               reliable              reliable    reliable             reliable             reliable
015               reliable            reliable     reliable         uncertain               reliable              reliable    reliable             reliable             reliable
```

Stability (nm) per tomogram:

```
variant  + affine polish 2%  + depth profile 0.5  + multistart  + outside penalty  + partial outside 0.25  + partial outside 0.5  + wedge  + wedge + multistart  current (MIND + NGF)
ts                                                                                                                                                                                   
001                    15.2                  8.3           6.0                0.9                     5.5                    1.1     13.3                   7.7                  11.1
002                    13.4                 12.7           4.7                3.3                     6.0                    4.9     12.7                   5.6                   7.7
003                     0.5                  0.0           0.0                0.0                     0.0                    0.0      0.0                   0.0                   0.0
004                     5.8                  2.7           0.0                3.0                     1.5                    1.5      0.0                   0.0                   1.5
005                    16.1                  5.2           6.9                1.8                     3.5                    4.5      1.9                   0.0                   8.9
006                     2.2                  6.8           1.2                1.9                     4.8                    7.8     39.3                  12.2                  12.0
007                     3.0                  4.6           0.8                1.0                     3.9                    3.7      2.1                   1.0                   0.6
008                    21.1                 30.6          16.3                2.2                    36.2                    5.7     27.4                  20.8                  29.8
009                     1.3                  0.0           0.0                0.0                     0.0                    0.0      0.0                   0.0                   0.0
010                    30.3                 10.3           1.0               20.9                     6.1                   23.1      0.0                   0.0                  16.1
011                     4.1                  2.5           0.0                0.0                     0.0                    0.0      0.0                   0.0                   0.0
012                     9.6                  0.0           0.0                0.0                     0.0                    0.0      4.0                   0.0                   2.5
013                     0.3                  0.0           0.0                0.0                     0.0                    0.0      1.0                   0.0                   0.0
015                     1.1                  3.0           0.4                4.3                     0.4                    3.4      1.7                   0.8                   1.6
```

## 2: depth posterior (overlap-only curve)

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


## 2: depth posterior (curve with the outside term)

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


## 4: learned channel trained on medium-vs-medium pairs only

# Learned channel trained on medium-vs-medium pairs only

pairs: 4, steps: 3000, device: cpu, total 13563 s

mean margin_z over the placed tomograms:

channel
fused_all          26.72
fused_classical    17.77
intensity          12.03
learned            23.16
membrane           15.42

hits (best peak within 4 px of the joint-fit position):

channel
fused_all          12
fused_classical    12
intensity          12
learned            12
membrane           12

top peak per channel for the unreliable tomograms (y, x, z):

- ts_006: intensity (960, 145, 7.98); membrane (960, 145, 12.66); learned (960, 145, 16.64); fused_classical (960, 145, 12.91); fused_all (960, 145, 18.33)
- ts_008: intensity (318, 633, 10.16); membrane (268, 132, 10.73); learned (268, 132, 16.48); fused_classical (268, 132, 12.25); fused_all (268, 132, 17.66)


## 5: footprint layout

# Footprint layout

nearest-neighbour centre distance (medium px): ts_001 245, ts_002 169, ts_003 169, ts_004 170, ts_005 269, ts_006 236, ts_007 236, ts_008 174, ts_009 170, ts_010 229, ts_011 229, ts_012 245, ts_013 229, ts_015 174

lattice from the 8 reliable centres: basis [228.9   0.3] and [591.4 279.2] px, RMS residual 28.2 px (113 nm)
(a high-mag footprint is about 152 px across; a residual well under that means the layout is regular)

free lattice nodes inside the medium image: 6
- ts_006 intensity peak [960. 145.] score 8.0: 591 px to nearest free node
- ts_006 intensity peak [115. 598.] score 6.2: 111 px to nearest free node
- ts_006 intensity peak [201. 874.] score 4.6: 115 px to nearest free node
- ts_006 membrane peak [960. 145.] score 12.7: 591 px to nearest free node
- ts_006 membrane peak [647. 283.] score 4.8: 435 px to nearest free node
- ts_006 membrane peak [716. 284.] score 4.8: 429 px to nearest free node
- ts_006 learned peak [960. 145.] score 16.6: 591 px to nearest free node
- ts_006 learned peak [881. 524.] score 5.6: 209 px to nearest free node
- ts_006 learned peak [467. 119.] score 5.0: 415 px to nearest free node
- ts_006 fused_classical peak [960. 145.] score 12.9: 591 px to nearest free node
- ts_006 fused_classical peak [609. 768.] score 4.8: 82 px to nearest free node
- ts_006 fused_classical peak [748. 277.] score 4.5: 432 px to nearest free node
- ts_006 fused_all peak [960. 145.] score 18.3: 591 px to nearest free node
- ts_006 fused_all peak [390. 724.] score 4.7: 164 px to nearest free node
- ts_006 fused_all peak [755. 719.] score 4.6: 29 px to nearest free node
- ts_008 intensity peak [318. 633.] score 10.2: 235 px to nearest free node
- ts_008 intensity peak [268. 133.] score 9.7: 306 px to nearest free node
- ts_008 intensity peak [285. 426.] score 8.5: 95 px to nearest free node
- ts_008 membrane peak [268. 132.] score 10.7: 307 px to nearest free node
- ts_008 membrane peak [447. 450.] score 6.5: 258 px to nearest free node
- ts_008 membrane peak [317. 635.] score 6.1: 233 px to nearest free node
- ts_008 learned peak [268. 132.] score 16.5: 307 px to nearest free node
- ts_008 learned peak [941. 948.] score 5.2: 288 px to nearest free node
- ts_008 learned peak [706. 514.] score 5.1: 208 px to nearest free node
- ts_008 fused_classical peak [268. 132.] score 12.2: 307 px to nearest free node
- ts_008 fused_classical peak [318. 633.] score 9.7: 235 px to nearest free node
- ts_008 fused_classical peak [286. 425.] score 8.1: 96 px to nearest free node
- ts_008 fused_all peak [268. 132.] score 17.7: 307 px to nearest free node
- ts_008 fused_all peak [317. 634.] score 8.1: 234 px to nearest free node
- ts_008 fused_all peak [285. 426.] score 7.1: 95 px to nearest free node

```
 ts      label centre_yx    node  dist_to_node_px  node_taken_by_reliable
001  uncertain  785, 686  (2, 0)             22.2                   False
002  uncertain  499, 671  (1, 0)             65.6                   False
003   reliable  336, 715  (0, 0)             14.4                   False
004   reliable  602, 404 (4, -1)             52.6                   False
005  uncertain  911, 448 (5, -1)             38.5                   False
006 unreliable  961, 145 (8, -2)             13.0                   False
007   reliable  725, 138 (7, -2)             22.7                   False
008 unreliable  268, 133 (5, -2)             25.2                   False
009   reliable  436, 440 (3, -1)             20.1                   False
010  uncertain  446, 990 (-2, 1)             11.7                   False
011   reliable  676, 983 (-1, 1)             11.1                   False
012   reliable 1027, 719  (3, 0)             20.1                   False
013   reliable  905, 984  (0, 1)             11.1                   False
015   reliable   97, 165 (4, -2)             42.8                   False
```


## 6: harder benchmark (smooth distortion, dose blur, shallow 0-12)

```
           name       kind  target_ncc  true_ncc reliability    ncc  margin_z  stability_nm  true_error_nm
0   hard_c45_00  synthetic        0.45      0.45    reliable  0.456    10.154         0.403          1.164
1   hard_c45_01  synthetic        0.45      0.45    reliable  0.454     9.605         0.221          2.959
2   hard_c45_02  synthetic        0.45      0.45   uncertain  0.451    13.060         8.821          0.779
3   hard_c45_03  synthetic        0.45      0.45    reliable  0.451    17.773         0.181          1.015
4   hard_c45_04  synthetic        0.45      0.45    reliable  0.451    15.899         0.570          1.367
5   hard_c45_05  synthetic        0.45      0.45    reliable  0.453    15.700         0.084          1.653
6   hard_c45_06  synthetic        0.45      0.45   uncertain  0.310     5.100        29.186         28.883
7   hard_c45_07  synthetic        0.45      0.45    reliable  0.451    17.026         0.495          0.718
8   hard_c35_00  synthetic        0.35      0.35    reliable  0.351    12.654         0.008          0.994
9   hard_c35_01  synthetic        0.35      0.35    reliable  0.351    10.134         0.105          0.891
10  hard_c35_02  synthetic        0.35      0.35   uncertain  0.271     4.563        25.769         20.975
11  hard_c35_03  synthetic        0.35      0.35   uncertain  0.322     7.469        15.712         13.509
12  hard_c35_04  synthetic        0.35      0.35    reliable  0.354     7.866         0.280          1.155
13  hard_c35_05  synthetic        0.35      0.35    reliable  0.354     4.672         2.627          1.803
14  hard_c35_06  synthetic        0.35      0.35   uncertain  0.287     5.811        13.501         21.036
15  hard_c35_07  synthetic        0.35      0.35    reliable  0.351    11.961         0.068          1.080
16  hard_c25_00  synthetic        0.25      0.25    reliable  0.250     4.231         1.276          1.484
17  hard_c25_01  synthetic        0.25      0.25    reliable  0.250     4.043         1.009          1.012
18  hard_c25_02  synthetic        0.25      0.25    reliable  0.251     7.595         0.222          1.907
19  hard_c25_03  synthetic        0.25      0.25    reliable  0.250     7.944         0.038          1.253
20  hard_c25_04  synthetic        0.25      0.25    reliable  0.251     5.280         0.173          2.128
21  hard_c25_05  synthetic        0.25      0.25    reliable  0.251     7.046         0.007          1.485
22  hard_c25_06  synthetic        0.25      0.25    reliable  0.251     5.437         1.055          1.392
23  hard_c25_07  synthetic        0.25      0.25    reliable  0.250     6.112         0.159          0.903
```

