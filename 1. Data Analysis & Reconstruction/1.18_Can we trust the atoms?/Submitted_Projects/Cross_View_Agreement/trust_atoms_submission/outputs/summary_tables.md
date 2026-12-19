
### Synthetic validation (9 scenes, 108 images): candidates

| method | TP | FP | FN | precision | recall | F1 | mean_err_px | median_err_px | failures | n_images |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 5142 | 2110 | 342 | 0.7090 | 0.9376 | 0.8075 | 0.7532 | 0.6725 | 31 | 108 |
| gaussian_only | 5321 | 58 | 163 | 0.9892 | 0.9703 | 0.9797 | 0.4727 | 0.3704 | 1 | 108 |
| union | 5399 | 2081 | 85 | 0.7218 | 0.9845 | 0.8329 | 0.4782 | 0.3735 | 25 | 108 |
| filtered_union_t0.5 | 5399 | 2081 | 85 | 0.7218 | 0.9845 | 0.8329 | 0.4782 | 0.3735 | 25 | 108 |
| filtered_union_t0.7 | 5394 | 2061 | 90 | 0.7235 | 0.9836 | 0.8338 | 0.4779 | 0.3732 | 25 | 108 |
| filtered_union_t0.85 | 5315 | 1302 | 169 | 0.8032 | 0.9692 | 0.8784 | 0.4775 | 0.3697 | 19 | 108 |

### Synthetic test (21 scenes, 252 images): all methods (selection frozen on validation)

| method | TP | FP | FN | precision | recall | F1 | mean_err_px | median_err_px | failures | n_images | F1_CI95 | err_CI95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 15438 | 4704 | 1050 | 0.7665 | 0.9363 | 0.8429 | 0.7285 | 0.6399 | 66 | 252 | [0.7884, 0.8852] | [0.7059, 0.7586] |
| gaussian_only | 15628 | 134 | 860 | 0.9915 | 0.9478 | 0.9692 | 0.4541 | 0.3527 | 1 | 252 | [0.9564, 0.9798] | [0.4340, 0.4790] |
| union | 16083 | 4700 | 405 | 0.7739 | 0.9754 | 0.8630 | 0.4702 | 0.3612 | 53 | 252 | [0.8095, 0.9039] | [0.4467, 0.5003] |
| filtered_union_t0.5 | 16059 | 4687 | 429 | 0.7741 | 0.9740 | 0.8626 | 0.4698 | 0.3607 | 53 | 252 | [0.8094, 0.9032] | [0.4459, 0.5002] |
| filtered_union_t0.7 | 15949 | 4459 | 539 | 0.7815 | 0.9673 | 0.8645 | 0.4694 | 0.3594 | 50 | 252 | [0.8114, 0.9060] | [0.4449, 0.5001] |
| filtered_union_t0.85 | 15690 | 3349 | 798 | 0.8241 | 0.9516 | 0.8833 | 0.4641 | 0.3555 | 39 | 252 | [0.8351, 0.9215] | [0.4373, 0.4967] |

### Synthetic test (21 scenes, 252 images): reliability vs coverage, final method (gaussian_only), official scorer

| score | coverage | accepted | total | failure_rate | reliable_yield | F1 | mean_err_px |
|---|---|---|---|---|---|---|---|
| official_gaussian | 0.2500 | 63 | 252 | 0.0159 | 0.2460 | 0.9572 | 0.3747 |
| official_gaussian | 0.5000 | 126 | 252 | 0.0079 | 0.4960 | 0.9625 | 0.4126 |
| official_gaussian | 0.7500 | 189 | 252 | 0.0053 | 0.7460 | 0.9649 | 0.4444 |
| official_gaussian | 1.0000 | 252 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| official_raw | 0.2500 | 63 | 252 | 0.0159 | 0.2460 | 0.9605 | 0.3904 |
| official_raw | 0.5000 | 126 | 252 | 0.0079 | 0.4960 | 0.9682 | 0.4236 |
| official_raw | 0.7500 | 189 | 252 | 0.0053 | 0.7460 | 0.9682 | 0.4421 |
| official_raw | 1.0000 | 252 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| agreement | 0.2500 | 63 | 252 | 0.0000 | 0.2500 | 0.9951 | 0.2442 |
| agreement | 0.5000 | 126 | 252 | 0.0000 | 0.5000 | 0.9877 | 0.3029 |
| agreement | 0.7500 | 189 | 252 | 0.0000 | 0.7500 | 0.9801 | 0.3881 |
| agreement | 1.0000 | 252 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| combined | 0.2500 | 63 | 252 | 0.0000 | 0.2500 | 0.9869 | 0.2307 |
| combined | 0.5000 | 126 | 252 | 0.0000 | 0.5000 | 0.9849 | 0.3075 |
| combined | 0.7500 | 189 | 252 | 0.0000 | 0.7500 | 0.9790 | 0.3959 |
| combined | 1.0000 | 252 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| random | 0.2500 | 63 | 252 | 0.0039 | 0.2490 | 0.9693 | 0.4548 |
| random | 0.5000 | 126 | 252 | 0.0040 | 0.4980 | 0.9692 | 0.4543 |
| random | 0.7500 | 189 | 252 | 0.0038 | 0.7471 | 0.9693 | 0.4540 |
| random | 1.0000 | 252 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |

### Synthetic test (21 scenes, 252 images): supplementary random tie-break (1000 seeds)

| score | coverage | failure_rate_mean | F1_mean | mean_err_mean |
|---|---|---|---|---|
| official_gaussian | 0.2500 | 0.0159 | 0.9572 | 0.3747 |
| official_gaussian | 0.5000 | 0.0079 | 0.9625 | 0.4126 |
| official_gaussian | 0.7500 | 0.0053 | 0.9649 | 0.4444 |
| official_gaussian | 1.0000 | 0.0040 | 0.9692 | 0.4541 |
| official_raw | 0.2500 | 0.0159 | 0.9605 | 0.3904 |
| official_raw | 0.5000 | 0.0079 | 0.9682 | 0.4236 |
| official_raw | 0.7500 | 0.0053 | 0.9682 | 0.4421 |
| official_raw | 1.0000 | 0.0040 | 0.9692 | 0.4541 |
| agreement | 0.2500 | 0.0000 | 0.9951 | 0.2442 |
| agreement | 0.5000 | 0.0000 | 0.9877 | 0.3029 |
| agreement | 0.7500 | 0.0000 | 0.9801 | 0.3881 |
| agreement | 1.0000 | 0.0040 | 0.9692 | 0.4541 |
| combined | 0.2500 | 0.0000 | 0.9869 | 0.2307 |
| combined | 0.5000 | 0.0000 | 0.9849 | 0.3075 |
| combined | 0.7500 | 0.0000 | 0.9790 | 0.3959 |
| combined | 1.0000 | 0.0040 | 0.9692 | 0.4541 |

### Synthetic test (21 scenes, 252 images): Spearman (grouped bootstrap 95% CI) and ties

| score | rho_F1 | F1_CI95 | rho_err | err_CI95 | n_err_excluded | distinct_scores | images_in_ties | zero_scores |
|---|---|---|---|---|---|---|---|---|
| official_gaussian | -0.0260 | [-0.246, 0.253] | -0.2433 | [-0.418, -0.117] | 0 | 252 | 0 | 0 |
| official_raw | 0.0957 | [-0.119, 0.313] | -0.2695 | [-0.461, -0.122] | 0 | 252 | 0 | 0 |
| agreement | 0.6136 | [0.527, 0.692] | -0.9052 | [-0.931, -0.881] | 0 | 183 | 91 | 0 |
| combined | 0.3915 | [0.299, 0.492] | -0.8879 | [-0.919, -0.853] | 0 | 252 | 0 | 0 |

### Synthetic test (21 scenes, 252 images): column-level FP rate by cross-view status (evaluation-only)

| stratum | n | fp | fp_rate |
|---|---|---|---|
| raw:matched | 15121 | 458 | 0.0303 |
| raw:raw_only | 5021 | 4246 | 0.8456 |
| gaussian:matched | 15121 | 106 | 0.0070 |
| gaussian:gaussian_only | 641 | 28 | 0.0437 |

Synthetic test (21 scenes, 252 images) column summary: `{"agreed_pairs": 15121, "agreed_pairs_both_fp": 96, "agreed_pairs_one_fp": 372, "gaussian_matched_tp": {"n": 15015, "spearman_displacement_vs_gt_error": 0.2511365435680295, "mean_gt_error_stable(d<=tau)": 0.4033443526093964, "mean_gt_error_unstable(d>tau)": 0.48303924518492247, "n_stable": 7841, "n_unstable": 7174}}`

### Synthetic test (21 scenes, 252 images): nearest-neighbour duplicate diagnostic

| method | n_points | nn_lt_2px | nn_lt_4px | raw_only_points | raw_only_nn_lt_2px | raw_only_nn_lt_4px |
|---|---|---|---|---|---|---|
| gaussian_only | 15762 | 0 | 0 | 0 | 0 | 0 |
| union | 20783 | 102 | 2376 | 5021 | 51 | 1370 |
| filtered_union_t0.5 | 20746 | 102 | 2341 | 5014 | 51 | 1352 |
| filtered_union_t0.7 | 20408 | 100 | 2162 | 4783 | 50 | 1259 |
| filtered_union_t0.85 | 19039 | 84 | 1667 | 3574 | 42 | 970 |

### Synthetic test (21 scenes, 252 images): official confidence distributions (raw vs Gaussian)

| set | n | min | p05 | median | max | mean |
|---|---|---|---|---|---|---|
| per_column:raw | 20142 | 0.4662 | 0.7588 | 0.9255 | 1.0000 | 0.9028 |
| per_column:gaussian | 15762 | 0.3301 | 0.6170 | 0.8846 | 1.0000 | 0.8485 |
| unmatched_per_column:raw_only | 5021 | 0.4662 | 0.7038 | 0.8938 | 1.0000 | 0.8829 |
| unmatched_per_column:gaussian_only | 641 | 0.4106 | 0.5055 | 0.8623 | 1.0000 | 0.8105 |
| image_level:raw | 252 | 0.7509 | 0.8255 | 0.9413 | 1.0000 | 0.9257 |
| image_level:gaussian | 252 | 0.5753 | 0.7313 | 0.9142 | 1.0000 | 0.8901 |

Unmatched retained fraction by t: `{"raw_only": {"0.0": 1.0, "0.5": 0.9986058554072894, "0.7": 0.9525990838478391, "0.85": 0.7118103963353913}, "gaussian_only": {"0.0": 1.0, "0.5": 0.953198127925117, "0.7": 0.7862714508580343, "0.85": 0.5366614664586583}}`; zero-detection images: `{'raw': 0, 'gaussian': 0}`; cross-view: `{'n_raw': 20142, 'n_gaussian': 15762, 'n_matched': 15121, 'n_raw_only': 5021, 'n_gaussian_only': 641}`

### Experimental (10 images): all methods (selection frozen on validation)

| method | TP | FP | FN | precision | recall | F1 | mean_err_px | median_err_px | failures | n_images |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 677 | 56 | 25 | 0.9236 | 0.9644 | 0.9436 | 0.4103 | 0.3409 | 0 | 10 |
| gaussian_only | 651 | 51 | 51 | 0.9274 | 0.9274 | 0.9274 | 0.2609 | 0.2074 | 0 | 10 |
| union | 679 | 55 | 23 | 0.9251 | 0.9672 | 0.9457 | 0.2743 | 0.2084 | 0 | 10 |
| filtered_union_t0.5 | 679 | 55 | 23 | 0.9251 | 0.9672 | 0.9457 | 0.2743 | 0.2084 | 0 | 10 |
| filtered_union_t0.7 | 679 | 55 | 23 | 0.9251 | 0.9672 | 0.9457 | 0.2743 | 0.2084 | 0 | 10 |
| filtered_union_t0.85 | 675 | 53 | 27 | 0.9272 | 0.9615 | 0.9441 | 0.2705 | 0.2084 | 0 | 10 |

### Experimental (10 images): reliability vs coverage, final method (gaussian_only), official scorer

| score | coverage | accepted | total | failure_rate | reliable_yield | F1 | mean_err_px |
|---|---|---|---|---|---|---|---|
| official_gaussian | 0.3000 | 3 | 10 | 0.0000 | 0.3000 | 0.9193 | 0.2164 |
| official_gaussian | 0.5000 | 5 | 10 | 0.0000 | 0.5000 | 0.9194 | 0.2242 |
| official_gaussian | 0.8000 | 8 | 10 | 0.0000 | 0.8000 | 0.9234 | 0.2435 |
| official_gaussian | 1.0000 | 10 | 10 | 0.0000 | 1.0000 | 0.9274 | 0.2609 |
| official_raw | 0.3000 | 3 | 10 | 0.0000 | 0.3000 | 0.9193 | 0.2164 |
| official_raw | 0.5000 | 5 | 10 | 0.0000 | 0.5000 | 0.9194 | 0.2242 |
| official_raw | 0.8000 | 8 | 10 | 0.0000 | 0.8000 | 0.9234 | 0.2435 |
| official_raw | 1.0000 | 10 | 10 | 0.0000 | 1.0000 | 0.9274 | 0.2609 |
| agreement | 0.3000 | 3 | 10 | 0.0000 | 0.3000 | 0.9275 | 0.2909 |
| agreement | 0.5000 | 5 | 10 | 0.0000 | 0.5000 | 0.9297 | 0.2689 |
| agreement | 0.8000 | 8 | 10 | 0.0000 | 0.8000 | 0.9304 | 0.2607 |
| agreement | 1.0000 | 10 | 10 | 0.0000 | 1.0000 | 0.9274 | 0.2609 |
| combined | 0.3000 | 3 | 10 | 0.0000 | 0.3000 | 0.9165 | 0.2232 |
| combined | 0.5000 | 5 | 10 | 0.0000 | 0.5000 | 0.9250 | 0.2266 |
| combined | 0.8000 | 8 | 10 | 0.0000 | 0.8000 | 0.9234 | 0.2435 |
| combined | 1.0000 | 10 | 10 | 0.0000 | 1.0000 | 0.9274 | 0.2609 |
| random | 0.3000 | 3 | 10 | 0.0000 | 0.3000 | 0.9273 | 0.2606 |
| random | 0.5000 | 5 | 10 | 0.0000 | 0.5000 | 0.9273 | 0.2603 |
| random | 0.8000 | 8 | 10 | 0.0000 | 0.8000 | 0.9274 | 0.2610 |
| random | 1.0000 | 10 | 10 | 0.0000 | 1.0000 | 0.9274 | 0.2609 |

### Experimental (10 images): supplementary random tie-break (1000 seeds)

| score | coverage | failure_rate_mean | F1_mean | mean_err_mean |
|---|---|---|---|---|
| official_gaussian | 0.3000 | 0.0000 | 0.9193 | 0.2164 |
| official_gaussian | 0.5000 | 0.0000 | 0.9194 | 0.2242 |
| official_gaussian | 0.8000 | 0.0000 | 0.9234 | 0.2435 |
| official_gaussian | 1.0000 | 0.0000 | 0.9274 | 0.2609 |
| official_raw | 0.3000 | 0.0000 | 0.9193 | 0.2164 |
| official_raw | 0.5000 | 0.0000 | 0.9194 | 0.2242 |
| official_raw | 0.8000 | 0.0000 | 0.9234 | 0.2435 |
| official_raw | 1.0000 | 0.0000 | 0.9274 | 0.2609 |
| agreement | 0.3000 | 0.0000 | 0.9275 | 0.2909 |
| agreement | 0.5000 | 0.0000 | 0.9297 | 0.2689 |
| agreement | 0.8000 | 0.0000 | 0.9304 | 0.2607 |
| agreement | 1.0000 | 0.0000 | 0.9274 | 0.2609 |
| combined | 0.3000 | 0.0000 | 0.9165 | 0.2232 |
| combined | 0.5000 | 0.0000 | 0.9250 | 0.2266 |
| combined | 0.8000 | 0.0000 | 0.9234 | 0.2435 |
| combined | 1.0000 | 0.0000 | 0.9274 | 0.2609 |

### Experimental (10 images): Spearman (grouped bootstrap 95% CI) and ties

| score | rho_F1 | F1_CI95 | rho_err | err_CI95 | n_err_excluded | distinct_scores | images_in_ties | zero_scores |
|---|---|---|---|---|---|---|---|---|
| official_gaussian | -0.3818 | [-0.923, 0.358] | -0.8545 | [-1.000, -0.437] | 0 | 10 | 0 | 0 |
| official_raw | -0.3212 | [-0.876, 0.422] | -0.8667 | [-1.000, -0.462] | 0 | 10 | 0 | 0 |
| agreement | 0.0545 | [-0.701, 0.877] | 0.1758 | [-0.699, 0.801] | 0 | 10 | 0 | 0 |
| combined | -0.2970 | [-0.922, 0.423] | -0.7455 | [-0.987, -0.217] | 0 | 10 | 0 | 0 |

### Experimental (10 images): column-level FP rate by cross-view status (evaluation-only)

| stratum | n | fp | fp_rate |
|---|---|---|---|
| raw:matched | 701 | 52 | 0.0742 |
| raw:raw_only | 32 | 4 | 0.1250 |
| gaussian:matched | 701 | 51 | 0.0728 |
| gaussian:gaussian_only | 1 | 0 | 0.0000 |

Experimental (10 images) column summary: `{"agreed_pairs": 701, "agreed_pairs_both_fp": 51, "agreed_pairs_one_fp": 1, "gaussian_matched_tp": {"n": 650, "spearman_displacement_vs_gt_error": 0.06361736677756362, "mean_gt_error_stable(d<=tau)": 0.25090945996432334, "mean_gt_error_unstable(d>tau)": 0.2876928295092947, "n_stable": 491, "n_unstable": 159}}`

### Experimental (10 images): nearest-neighbour duplicate diagnostic

| method | n_points | nn_lt_2px | nn_lt_4px | raw_only_points | raw_only_nn_lt_2px | raw_only_nn_lt_4px |
|---|---|---|---|---|---|---|
| gaussian_only | 702 | 0 | 0 | 0 | 0 | 0 |
| union | 734 | 0 | 0 | 32 | 0 | 0 |
| filtered_union_t0.5 | 734 | 0 | 0 | 32 | 0 | 0 |
| filtered_union_t0.7 | 734 | 0 | 0 | 32 | 0 | 0 |
| filtered_union_t0.85 | 728 | 0 | 0 | 27 | 0 | 0 |

### Experimental (10 images): official confidence distributions (raw vs Gaussian)

| set | n | min | p05 | median | max | mean |
|---|---|---|---|---|---|---|
| per_column:raw | 733 | 0.7896 | 0.8733 | 0.9476 | 0.9777 | 0.9377 |
| per_column:gaussian | 702 | 0.7539 | 0.8356 | 0.9340 | 0.9731 | 0.9207 |
| unmatched_per_column:raw_only | 32 | 0.7896 | 0.8170 | 0.8767 | 0.9119 | 0.8705 |
| unmatched_per_column:gaussian_only | 1 | 0.8461 | 0.8461 | 0.8461 | 0.8461 | 0.8461 |
| image_level:raw | 10 | 0.9284 | 0.9289 | 0.9506 | 0.9668 | 0.9489 |
| image_level:gaussian | 10 | 0.9070 | 0.9086 | 0.9379 | 0.9623 | 0.9361 |

Unmatched retained fraction by t: `{"raw_only": {"0.0": 1.0, "0.5": 1.0, "0.7": 1.0, "0.85": 0.84375}, "gaussian_only": {"0.0": 1.0, "0.5": 1.0, "0.7": 1.0, "0.85": 0.0}}`; zero-detection images: `{'raw': 0, 'gaussian': 0}`; cross-view: `{'n_raw': 733, 'n_gaussian': 702, 'n_matched': 701, 'n_raw_only': 32, 'n_gaussian_only': 1}`

### Synthetic test per noise level (21 images each)

| noise | raw_F1 | raw_err | raw_fail | gauss_F1 | gauss_err | gauss_fail | union_F1 | union_err | union_fail | mean_official_gaussian | mean_official_raw | mean_agreement | mean_combined | rhoF1_offG | rhoF1_comb | rhoErr_offG | rhoErr_comb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noise-00 | 0.9908 | 0.1838 | 0 | 0.9864 | 0.1685 | 0 | 0.9908 | 0.1717 | 0 | 0.9608 | 0.9682 | 0.9942 | 0.9501 | -0.1468 | 0.4214 | 0.2195 | -0.6325 |
| noise-01 | 0.9919 | 0.4016 | 0 | 0.9852 | 0.2169 | 0 | 0.9941 | 0.2241 | 0 | 0.9326 | 0.9494 | 0.9845 | 0.4750 | -0.2150 | 0.1028 | 0.5766 | 0.0468 |
| noise-02 | 0.9886 | 0.5143 | 0 | 0.9837 | 0.2569 | 0 | 0.9923 | 0.2676 | 0 | 0.9126 | 0.9377 | 0.9813 | 0.4159 | -0.1325 | 0.4788 | 0.4091 | -0.2948 |
| noise-03 | 0.9828 | 0.6032 | 0 | 0.9845 | 0.3098 | 0 | 0.9887 | 0.3211 | 0 | 0.8970 | 0.9290 | 0.9707 | 0.3624 | -0.0234 | 0.2958 | 0.5403 | -0.2532 |
| noise-04 | 0.9760 | 0.6756 | 0 | 0.9815 | 0.3534 | 0 | 0.9808 | 0.3707 | 0 | 0.8904 | 0.9287 | 0.9610 | 0.3356 | -0.0775 | -0.1463 | 0.6701 | -0.3857 |
| noise-05 | 0.9594 | 0.7396 | 0 | 0.9773 | 0.4001 | 0 | 0.9710 | 0.4166 | 0 | 0.8883 | 0.9286 | 0.9427 | 0.3056 | -0.0670 | 0.1412 | 0.5247 | -0.4286 |
| noise-06 | 0.9281 | 0.8358 | 2 | 0.9789 | 0.4773 | 0 | 0.9461 | 0.4945 | 1 | 0.8815 | 0.9262 | 0.9057 | 0.2664 | -0.1911 | 0.2191 | 0.5844 | -0.6571 |
| noise-07 | 0.8852 | 0.8824 | 5 | 0.9736 | 0.5187 | 0 | 0.9084 | 0.5342 | 3 | 0.8765 | 0.9229 | 0.8543 | 0.2415 | -0.1495 | 0.1627 | 0.5961 | -0.4338 |
| noise-08 | 0.8125 | 0.9567 | 11 | 0.9724 | 0.5868 | 0 | 0.8425 | 0.5981 | 7 | 0.8692 | 0.9138 | 0.7775 | 0.2236 | -0.0788 | 0.0571 | 0.6104 | -0.2390 |
| noise-09 | 0.7586 | 0.9857 | 13 | 0.9603 | 0.6707 | 0 | 0.8001 | 0.6884 | 11 | 0.8589 | 0.9075 | 0.7193 | 0.2194 | -0.4807 | 0.5938 | 0.7987 | -0.5169 |
| noise-10 | 0.6467 | 1.0371 | 16 | 0.9432 | 0.7351 | 0 | 0.6917 | 0.7538 | 15 | 0.8565 | 0.9019 | 0.6385 | 0.1770 | -0.3311 | 0.2724 | 0.8636 | -0.7182 |
| noise-11 | 0.5004 | 1.0691 | 19 | 0.9013 | 0.8227 | 1 | 0.5461 | 0.8385 | 16 | 0.8572 | 0.8945 | 0.5426 | 0.1715 | -0.5770 | 0.6179 | 0.7740 | -0.3052 |

### Synthetic test per base scene (12 variants each)

| scene | raw_F1 | raw_err | raw_fail | gauss_F1 | gauss_err | gauss_fail | union_F1 | union_err | union_fail |
|---|---|---|---|---|---|---|---|---|---|
| 00000 | 0.5495 | 0.8347 | 5 | 0.9748 | 0.5675 | 0 | 0.5794 | 0.5673 | 5 |
| 00001 | 0.9298 | 0.6988 | 1 | 0.9801 | 0.4245 | 0 | 0.9464 | 0.4446 | 0 |
| 00003 | 0.8591 | 0.7343 | 3 | 0.9646 | 0.4559 | 0 | 0.8886 | 0.4616 | 2 |
| 00004 | 0.8958 | 0.7214 | 3 | 0.9967 | 0.4335 | 0 | 0.9064 | 0.4335 | 3 |
| 00007 | 0.6023 | 0.8926 | 6 | 0.8531 | 0.5747 | 0 | 0.6226 | 0.6608 | 6 |
| 00010 | 0.7528 | 0.7727 | 5 | 0.9286 | 0.5320 | 1 | 0.7816 | 0.5592 | 3 |
| 00012 | 0.7926 | 0.7444 | 4 | 0.9942 | 0.4910 | 0 | 0.8081 | 0.4912 | 2 |
| 00014 | 0.8804 | 0.7222 | 1 | 0.9520 | 0.4803 | 0 | 0.8992 | 0.5051 | 1 |
| 00015 | 0.6236 | 0.7675 | 4 | 0.9650 | 0.5102 | 0 | 0.6397 | 0.5197 | 4 |
| 00016 | 0.7204 | 0.8230 | 4 | 0.9297 | 0.4811 | 0 | 0.7456 | 0.5306 | 4 |
| 00018 | 0.8448 | 0.7585 | 4 | 0.9818 | 0.4892 | 0 | 0.8683 | 0.4934 | 4 |
| 00019 | 0.8356 | 0.7233 | 3 | 0.9839 | 0.4993 | 0 | 0.8755 | 0.5028 | 3 |
| 00020 | 0.8967 | 0.7813 | 3 | 0.9918 | 0.4559 | 0 | 0.9121 | 0.4557 | 2 |
| 00021 | 0.7003 | 0.8160 | 5 | 0.9180 | 0.4751 | 0 | 0.7256 | 0.5326 | 5 |
| 00022 | 0.9135 | 0.7334 | 2 | 0.9970 | 0.4153 | 0 | 0.9204 | 0.4162 | 2 |
| 00023 | 0.9321 | 0.6618 | 1 | 0.9610 | 0.4083 | 0 | 0.9554 | 0.4260 | 0 |
| 00025 | 0.7197 | 0.8074 | 6 | 0.9245 | 0.5118 | 0 | 0.7508 | 0.5644 | 4 |
| 00026 | 0.9304 | 0.6940 | 2 | 0.9978 | 0.4147 | 0 | 0.9469 | 0.4154 | 0 |
| 00027 | 0.8188 | 0.7557 | 4 | 0.9809 | 0.4928 | 0 | 0.8404 | 0.4976 | 3 |
| 00028 | 0.9583 | 0.6640 | 0 | 0.9799 | 0.3915 | 0 | 0.9710 | 0.4062 | 0 |
| 00029 | 0.9392 | 0.6930 | 0 | 0.9929 | 0.4240 | 0 | 0.9571 | 0.4217 | 0 |

Scene variation: `{"raw": {"f1_min": 0.5495093666369313, "f1_median": 0.8448415922014623, "f1_max": 0.9582772543741588, "err_min": 0.6617551787508527, "err_median": 0.744436899576343, "err_max": 0.8925870740470008}, "gaussian_only": {"f1_min": 0.8530559167750326, "f1_median": 0.979906413432425, "f1_max": 0.9978021978021978, "err_min": 0.39152515194635645, "err_median": 0.4802708466878473, "err_max": 0.5746763956637818}, "union": {"f1_min": 0.5794066317626527, "f1_median": 0.8754716981132076, "f1_max": 0.9710029263101889, "err_min": 0.4061656664721857, "err_median": 0.4933564308569336, "err_max": 0.6608439279603942}}`

Experimental 00007 column-level: `{"raw:matched": {"n": 79, "fp": 13, "fp_rate": 0.16455696202531644}, "raw:raw_only": {"n": 1, "fp": 0, "fp_rate": 0.0}, "gaussian:matched": {"n": 79, "fp": 13, "fp_rate": 0.16455696202531644}, "gaussian:gaussian_only": {"n": 0, "fp": 0, "fp_rate": null}, "agreed_pairs": 79, "agreed_pairs_both_fp": 13, "agreed_pairs_one_fp": 0, "gaussian_matched_tp": {"n": 66, "spearman_displacement_vs_gt_error": 0.020645026615175872, "mean_gt_error_stable(d<=tau)": 0.23295422974945723, "mean_gt_error_unstable(d>tau)": 0.2824542556048491, "n_stable": 44, "n_unstable": 22}}`
