# Interval coverage on twins (WP9; 2026-12-17T11:32:13Z, code c424df7+uncommitted)

Target 85–95 % for 90 % intervals (07 § 12). Atlas twins (results/tables/atlas_rows.csv) were not used to set the twin spread that widens the intervals. No per-class bias correction is applied to them (they are not a class).

| parameter   | data            |   n |   covered |   coverage | note                                                                                              |
|:------------|:----------------|----:|----------:|-----------:|:--------------------------------------------------------------------------------------------------|
| kon         | atlas twins     |  18 |        16 |      0.889 | production interval (posterior over (L_ref, f), widened by the depletion-twin spread)             |
| kloss       | atlas twins     |  18 |        15 |      0.833 | as kon                                                                                            |
| koff        | atlas twins     |  18 |        18 |      1     | movie alone (flat prior on f), production widening                                                |
| kdig        | atlas twins     |  18 |        18 |      1     | movie alone (flat prior on f), production widening                                                |
| D_anchor    | atlas twins     |  18 |        15 |      0.833 | twin-spread part only (fit standard error not stored): a lower bound                              |
| kdig        | depletion twins |  24 |        22 |      0.917 | production: class prior (WP7 twin check, hierarchy_v5.md), 15 class-consistent + 9 counterfactual |

Per atlas cell (covered of n):

| cell     |   kon |   kloss |   koff |   kdig |   D_anchor |
|:---------|------:|--------:|-------:|-------:|-----------:|
| dt_0.2   |     2 |       2 |      2 |      2 |          2 |
| dt_5     |     2 |       2 |      2 |      2 |          2 |
| len_0.5  |     2 |       2 |      2 |      2 |          2 |
| len_2    |     2 |       2 |      2 |      2 |          2 |
| lps_1/6  |     0 |       0 |      2 |      2 |          1 |
| lps_6    |     2 |       2 |      2 |      2 |          2 |
| part_1/6 |     2 |       1 |      2 |      2 |          0 |
| part_6   |     2 |       2 |      2 |      2 |          2 |
| ref      |     2 |       2 |      2 |      2 |          2 |

