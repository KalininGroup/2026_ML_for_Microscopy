# Learned channel in the 2D fusion

## 1, 3, 7: joint-fit variants vs the current pipeline

```
variant                          previous (MIND + NGF)  + wedge + multistart + wedge + multistart + outside penalty + depth profile 0.5 + partial outside 0.25 final: + partial outside 0.5 + affine polish 2% final + learned channel
labels (rel/unc/unrel)                           8/4/2    9/3/2        9/4/1               10/2/2            10/3/1               7/5/2                  9/3/2                        9/3/2              5/8/1                  10/3/1
reliable cross-rec median nm                      1.62     1.71         1.67                 2.27              1.82                2.44                   2.14                         1.55               4.13                    1.35
reliable cross-rec max nm                         3.79    92.24        88.27                88.78             10.37                5.28                  10.35                         3.78                5.5                   52.81
placed 12 cross-rec median nm                     2.46     2.42         1.92                 2.49              2.75                4.67                    2.9                         2.06               4.81                    1.61
uncertain-4 stability median nm                  10.01     7.26         5.31                 2.82              2.54                 9.3                   5.75                         4.72              15.62                     3.4
raw labels                                       7/6/1   11/1/2        8/4/2               10/3/1             9/3/2               7/5/2                  8/4/2                       11/2/1              5/7/2                  10/3/1
deconv labels                                    8/5/1    8/5/1       10/4/0                9/4/1            11/2/1               6/7/1                 10/4/0                        9/4/1              6/7/1                  10/3/1
synthetic within 4 nm                            23/24    23/24        23/24                23/24             19/24               22/24                  23/24                        23/24              23/24                   23/24
synthetic median error nm                         0.85     0.71         0.82                 0.74              1.09                0.96                   0.81                         0.86               1.15                    0.85
synthetic reliable max error nm                   2.44     2.21         2.39                 2.49              4.83                4.95                   2.27                         2.37               3.09                    2.37
synthetic labels (rel/unc/unrel)                22/1/1   22/1/1       22/2/0               22/1/1            20/3/1              21/1/2                 22/1/1                       22/1/1             22/1/1                  23/0/1
null labels (rel/unc/unrel)                     0/0/28  not run      not run              not run            0/0/28              0/0/28                 0/0/28                       0/0/28             0/0/28                  0/0/28
minutes per tomogram                              3.74     6.25        10.56                15.03              6.98                6.61                   5.56                         7.67              14.79                    6.33
```

Adoption rule (decided before the runs):

- **previous (MIND + NGF)**: fails (synthetic reliable max <= baseline (2.37 nm)); labels 8/4/2
- **+ wedge**: fails (reliable cross-rec max <= 4 nm, 28/28 null unreliable); labels 9/3/2
- **+ multistart**: fails (reliable cross-rec max <= 4 nm, 28/28 null unreliable); labels 9/4/1
- **+ wedge + multistart**: fails (reliable cross-rec max <= 4 nm, synthetic reliable max <= baseline (2.37 nm), 28/28 null unreliable); labels 10/2/2
- **+ outside penalty**: fails (reliable cross-rec max <= 4 nm, >= 23/24 synthetic within 4 nm, synthetic reliable max <= baseline (2.37 nm)); labels 10/3/1
- **+ depth profile 0.5**: fails (reliable cross-rec max <= 4 nm, >= 23/24 synthetic within 4 nm, synthetic reliable max <= baseline (2.37 nm)); labels 7/5/2
- **+ partial outside 0.25**: fails (reliable cross-rec max <= 4 nm); labels 9/3/2
- **final: + partial outside 0.5**: PASSES (all checks met); labels 9/3/2
- **+ affine polish 2%**: fails (reliable cross-rec max <= 4 nm, synthetic reliable max <= baseline (2.37 nm)); labels 5/8/1
- **final + learned channel**: fails (reliable cross-rec max <= 4 nm); labels 10/3/1

Labels per tomogram:

```
variant + affine polish 2% + depth profile 0.5 + multistart + outside penalty + partial outside 0.25     + wedge + wedge + multistart final + learned channel final: + partial outside 0.5 previous (MIND + NGF)
ts                                                                                                                                                                                                              
001              uncertain           uncertain    uncertain          reliable              uncertain   uncertain            uncertain                reliable                     reliable             uncertain
002              uncertain           uncertain    uncertain          reliable              uncertain   uncertain            uncertain               uncertain                    uncertain             uncertain
003               reliable            reliable     reliable          reliable               reliable    reliable             reliable                reliable                     reliable              reliable
004              uncertain            reliable     reliable          reliable               reliable    reliable             reliable                reliable                     reliable              reliable
005              uncertain           uncertain    uncertain          reliable               reliable    reliable             reliable                reliable                    uncertain             uncertain
006              uncertain          unreliable    uncertain         uncertain             unreliable  unreliable           unreliable               uncertain                   unreliable            unreliable
007               reliable           uncertain     reliable          reliable               reliable    reliable             reliable                reliable                     reliable              reliable
008             unreliable          unreliable   unreliable        unreliable             unreliable  unreliable           unreliable              unreliable                   unreliable            unreliable
009               reliable            reliable     reliable          reliable               reliable    reliable             reliable                reliable                     reliable              reliable
010              uncertain           uncertain     reliable         uncertain              uncertain    reliable             reliable               uncertain                    uncertain             uncertain
011              uncertain            reliable     reliable          reliable               reliable    reliable             reliable                reliable                     reliable              reliable
012              uncertain            reliable     reliable          reliable               reliable   uncertain             reliable                reliable                     reliable              reliable
013               reliable            reliable     reliable          reliable               reliable    reliable             reliable                reliable                     reliable              reliable
015               reliable            reliable     reliable         uncertain               reliable    reliable             reliable                reliable                     reliable              reliable
```

Stability (nm) per tomogram:

```
variant  + affine polish 2%  + depth profile 0.5  + multistart  + outside penalty  + partial outside 0.25  + wedge  + wedge + multistart  final + learned channel  final: + partial outside 0.5  previous (MIND + NGF)
ts                                                                                                                                                                                                                    
001                    15.2                  8.3           6.0                0.9                     5.5     13.3                   7.7                      0.8                           1.1                   11.1
002                    13.4                 12.7           4.7                3.3                     6.0     12.7                   5.6                      5.0                           4.9                    7.7
003                     0.5                  0.0           0.0                0.0                     0.0      0.0                   0.0                      0.0                           0.0                    0.0
004                     5.8                  2.7           0.0                3.0                     1.5      0.0                   0.0                      3.0                           1.5                    1.5
005                    16.1                  5.2           6.9                1.8                     3.5      1.9                   0.0                      1.8                           4.5                    8.9
006                     2.2                  6.8           1.2                1.9                     4.8     39.3                  12.2                      2.2                           7.8                   12.0
007                     3.0                  4.6           0.8                1.0                     3.9      2.1                   1.0                      3.1                           3.7                    0.6
008                    21.1                 30.6          16.3                2.2                    36.2     27.4                  20.8                      6.6                           5.7                   29.8
009                     1.3                  0.0           0.0                0.0                     0.0      0.0                   0.0                      0.0                           0.0                    0.0
010                    30.3                 10.3           1.0               20.9                     6.1      0.0                   0.0                     23.1                          23.1                   16.1
011                     4.1                  2.5           0.0                0.0                     0.0      0.0                   0.0                      0.0                           0.0                    0.0
012                     9.6                  0.0           0.0                0.0                     0.0      4.0                   0.0                      0.0                           0.0                    2.5
013                     0.3                  0.0           0.0                0.0                     0.0      1.0                   0.0                      0.0                           0.0                    0.0
015                     1.1                  3.0           0.4                4.3                     0.4      1.7                   0.8                      3.7                           3.4                    1.6
```

