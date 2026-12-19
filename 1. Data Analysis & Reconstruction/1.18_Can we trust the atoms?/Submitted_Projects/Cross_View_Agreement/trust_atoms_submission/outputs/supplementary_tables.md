# Supplementary results (separate from the official 30-scene benchmark)

Replication = frozen method on held-out synthetic scenes 30-499 (same procedural generator). Rows marked POST HOC were motivated after viewing frozen results.


## Full-set metrics (official evaluator)

| set | method | TP | FP | FN | F1 [95% CI] | mean err px [95% CI] | median err | failures / images |
|---|---|---|---|---|---|---|---|---|
| original test (21 scenes) | raw | 15438 | 4704 | 1050 | 0.8429 [0.7884, 0.8852] | 0.7285 [0.7059, 0.7586] | 0.6399 | 66 / 252 |
| original test (21 scenes) | gaussian_only | 15628 | 134 | 860 | 0.9692 [0.9564, 0.9798] | 0.4541 [0.4340, 0.4790] | 0.3527 | 1 / 252 |
| original test (21 scenes) | union | 16083 | 4700 | 405 | 0.8630 [0.8095, 0.9039] | 0.4702 [0.4467, 0.5003] | 0.3612 | 53 / 252 |
| replication (470 scenes) | raw | 319927 | 106463 | 25841 | 0.8287 [0.8197, 0.8376] | 0.7383 [0.7328, 0.7433] | 0.6491 | 1537 / 5640 |
| replication (470 scenes) | gaussian_only | 319562 | 3519 | 26206 | 0.9556 [0.9511, 0.9595] | 0.4606 [0.4562, 0.4649] | 0.3530 | 145 / 5640 |
| replication (470 scenes) | union | 333429 | 106482 | 12339 | 0.8488 [0.8399, 0.8576] | 0.4828 [0.4777, 0.4879] | 0.3658 | 1249 / 5640 |

## Ranking the final (Gaussian-only) predictions

| set | score | rho(F1) [CI] | rho(err) [CI] | cov | accepted | fail rate | reliable yield | F1 | mean err |
|---|---|---|---|---|---|---|---|---|---|
| original test | official_gaussian | -0.026 [-0.25, +0.25] | -0.243 [-0.42, -0.12] | 0.25 | 63 | 0.0159 | 0.2460 | 0.9572 | 0.3747 |
| original test | official_gaussian |  |  | 0.50 | 126 | 0.0079 | 0.4960 | 0.9625 | 0.4126 |
| original test | official_gaussian |  |  | 0.75 | 189 | 0.0053 | 0.7460 | 0.9649 | 0.4444 |
| original test | official_gaussian |  |  | 1.00 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| original test | official_raw | +0.096 [-0.12, +0.31] | -0.270 [-0.46, -0.12] | 0.25 | 63 | 0.0159 | 0.2460 | 0.9605 | 0.3904 |
| original test | official_raw |  |  | 0.50 | 126 | 0.0079 | 0.4960 | 0.9682 | 0.4236 |
| original test | official_raw |  |  | 0.75 | 189 | 0.0053 | 0.7460 | 0.9682 | 0.4421 |
| original test | official_raw |  |  | 1.00 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| original test | agreement | +0.614 [+0.53, +0.69] | -0.905 [-0.93, -0.88] | 0.25 | 63 | 0.0000 | 0.2500 | 0.9951 | 0.2442 |
| original test | agreement |  |  | 0.50 | 126 | 0.0000 | 0.5000 | 0.9877 | 0.3029 |
| original test | agreement |  |  | 0.75 | 189 | 0.0000 | 0.7500 | 0.9801 | 0.3881 |
| original test | agreement |  |  | 1.00 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| original test | combined | +0.392 [+0.30, +0.49] | -0.888 [-0.92, -0.85] | 0.25 | 63 | 0.0000 | 0.2500 | 0.9869 | 0.2307 |
| original test | combined |  |  | 0.50 | 126 | 0.0000 | 0.5000 | 0.9849 | 0.3075 |
| original test | combined |  |  | 0.75 | 189 | 0.0000 | 0.7500 | 0.9790 | 0.3959 |
| original test | combined |  |  | 1.00 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| original test | raw_count (POST HOC) | +0.161 [-0.08, +0.44] | -0.395 [-0.57, -0.26] | 0.25 | 63 | 0.0000 | 0.2500 | 0.9631 | 0.3318 |
| original test | raw_count (POST HOC) |  |  | 0.50 | 126 | 0.0000 | 0.5000 | 0.9765 | 0.3693 |
| original test | raw_count (POST HOC) |  |  | 0.75 | 189 | 0.0000 | 0.7500 | 0.9747 | 0.4402 |
| original test | raw_count (POST HOC) |  |  | 1.00 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| original test | random |  |  | 0.25 | 63 | 0.0039 | 0.2490 | 0.9693 | 0.4548 |
| original test | random |  |  | 0.50 | 126 | 0.0040 | 0.4980 | 0.9692 | 0.4543 |
| original test | random |  |  | 0.75 | 189 | 0.0038 | 0.7471 | 0.9693 | 0.4540 |
| original test | random |  |  | 1.00 | 252 | 0.0040 | 0.9960 | 0.9692 | 0.4541 |
| replication | official_gaussian | +0.022 [-0.04, +0.08] | -0.332 [-0.37, -0.29] | 0.25 | 1410 | 0.0688 | 0.2328 | 0.9374 | 0.3746 |
| replication | official_gaussian |  |  | 0.50 | 2820 | 0.0436 | 0.4782 | 0.9506 | 0.3922 |
| replication | official_gaussian |  |  | 0.75 | 4230 | 0.0312 | 0.7266 | 0.9549 | 0.4210 |
| replication | official_gaussian |  |  | 1.00 | 5640 | 0.0257 | 0.9743 | 0.9556 | 0.4606 |
| replication | official_raw | +0.066 [+0.01, +0.12] | -0.326 [-0.36, -0.29] | 0.25 | 1410 | 0.0645 | 0.2339 | 0.9424 | 0.3798 |
| replication | official_raw |  |  | 0.50 | 2820 | 0.0387 | 0.4807 | 0.9532 | 0.4039 |
| replication | official_raw |  |  | 0.75 | 4230 | 0.0296 | 0.7278 | 0.9560 | 0.4248 |
| replication | official_raw |  |  | 1.00 | 5640 | 0.0257 | 0.9743 | 0.9556 | 0.4606 |
| replication | agreement | +0.592 [+0.57, +0.61] | -0.886 [-0.89, -0.88] | 0.25 | 1410 | 0.0014 | 0.2496 | 0.9924 | 0.2467 |
| replication | agreement |  |  | 0.50 | 2820 | 0.0018 | 0.4991 | 0.9809 | 0.3034 |
| replication | agreement |  |  | 0.75 | 4230 | 0.0092 | 0.7431 | 0.9684 | 0.3832 |
| replication | agreement |  |  | 1.00 | 5640 | 0.0257 | 0.9743 | 0.9556 | 0.4606 |
| replication | combined | +0.350 [+0.33, +0.37] | -0.898 [-0.90, -0.89] | 0.25 | 1410 | 0.0149 | 0.2463 | 0.9714 | 0.2246 |
| replication | combined |  |  | 0.50 | 2820 | 0.0131 | 0.4934 | 0.9700 | 0.3052 |
| replication | combined |  |  | 0.75 | 4230 | 0.0149 | 0.7388 | 0.9645 | 0.3900 |
| replication | combined |  |  | 1.00 | 5640 | 0.0257 | 0.9743 | 0.9556 | 0.4606 |
| replication | raw_count (POST HOC) | +0.406 [+0.35, +0.46] | -0.439 [-0.47, -0.41] | 0.25 | 1410 | 0.0121 | 0.2470 | 0.9750 | 0.3469 |
| replication | raw_count (POST HOC) |  |  | 0.50 | 2820 | 0.0092 | 0.4954 | 0.9714 | 0.3788 |
| replication | raw_count (POST HOC) |  |  | 0.75 | 4230 | 0.0109 | 0.7418 | 0.9669 | 0.4154 |
| replication | raw_count (POST HOC) |  |  | 1.00 | 5640 | 0.0257 | 0.9743 | 0.9556 | 0.4606 |
| replication | random |  |  | 0.25 | 1410 | 0.0256 | 0.2436 | 0.9556 | 0.4606 |
| replication | random |  |  | 0.50 | 2820 | 0.0256 | 0.4872 | 0.9556 | 0.4607 |
| replication | random |  |  | 0.75 | 4230 | 0.0257 | 0.7307 | 0.9556 | 0.4608 |
| replication | random |  |  | 1.00 | 5640 | 0.0257 | 0.9743 | 0.9556 | 0.4606 |

## Within-noise-level Spearman, replication (470 scenes per level): rho(F1) / rho(err)

| noise | Gauss F1 | Gauss fails | official_G | official_R | agreement | combined | raw_count (POST HOC) |
|---|---|---|---|---|---|---|---|
| noise-00 | 0.9743 | 6 | -0.11 / +0.21 | -0.11 / +0.21 | +0.81 / -0.11 | +0.44 / -0.51 | +0.09 / +0.15 |
| noise-01 | 0.9737 | 5 | -0.11 / +0.19 | -0.09 / +0.18 | +0.85 / -0.09 | +0.07 / -0.06 | +0.13 / +0.21 |
| noise-02 | 0.9724 | 6 | -0.06 / +0.23 | -0.04 / +0.22 | +0.84 / -0.07 | +0.05 / -0.13 | +0.17 / +0.27 |
| noise-03 | 0.9714 | 5 | -0.06 / +0.23 | -0.03 / +0.20 | +0.76 / -0.20 | +0.03 / -0.27 | +0.22 / +0.27 |
| noise-04 | 0.9696 | 5 | -0.07 / +0.29 | -0.03 / +0.26 | +0.75 / -0.14 | +0.06 / -0.24 | +0.22 / +0.30 |
| noise-05 | 0.9680 | 4 | -0.07 / +0.34 | -0.03 / +0.32 | +0.60 / -0.30 | +0.05 / -0.29 | +0.26 / +0.40 |
| noise-06 | 0.9649 | 3 | -0.10 / +0.38 | -0.06 / +0.35 | +0.50 / -0.38 | +0.08 / -0.37 | +0.25 / +0.37 |
| noise-07 | 0.9619 | 6 | -0.06 / +0.44 | -0.05 / +0.39 | +0.35 / -0.42 | +0.01 / -0.43 | +0.34 / +0.34 |
| noise-08 | 0.9554 | 5 | -0.12 / +0.46 | -0.06 / +0.38 | +0.29 / -0.45 | +0.06 / -0.37 | +0.32 / +0.25 |
| noise-09 | 0.9454 | 9 | -0.17 / +0.55 | -0.12 / +0.46 | +0.26 / -0.46 | +0.07 / -0.25 | +0.27 / +0.22 |
| noise-10 | 0.9263 | 22 | -0.37 / +0.59 | -0.29 / +0.51 | +0.35 / -0.48 | +0.12 / -0.30 | +0.36 / -0.02 |
| noise-11 | 0.8814 | 69 | -0.51 / +0.68 | -0.38 / +0.49 | +0.41 / -0.57 | +0.11 / -0.31 | +0.39 / -0.28 |

## Column-level discrimination of reference-unmatched (FP) detections (POST HOC)

| set | view | FP rate agreed | FP rate single-view | flag recall of FPs | AUROC flag | AUROC instability | rho(disp, ref err) matched TP |
|---|---|---|---|---|---|---|---|
| original test | raw | 0.0303 | 0.8456 | 0.9026 | 0.926 | 0.953 | 0.683 |
| original test | gaussian | 0.0070 | 0.0437 | 0.2090 | 0.585 | 0.597 | 0.251 |
| replication | raw | 0.0335 | 0.8224 | 0.9025 | 0.919 | 0.943 | 0.683 |
| replication | gaussian | 0.0096 | 0.0416 | 0.1597 | 0.560 | 0.553 | 0.266 |
| experimental | raw | 0.0742 | 0.1250 | 0.0714 | 0.515 | 0.521 | 0.636 |
| experimental | gaussian | 0.0728 | 0.0000 | 0.0000 | 0.499 | 0.496 | 0.064 |

## Official-confidence saturation (POST HOC)

Replication: noise==0 in 18 images; official_G >= 1-1e-6 in 18; union 18, of which failures 18.

| image | noise level | F1 | official_G | agreement | frac pixels at min | frac residual = median |
|---|---|---|---|---|---|---|
| adder-00054-noise-11 | noise-11 | 0.406 | 1.000000 | 0.379 | 0.982 | 0.608 |
| adder-00095-noise-11 | noise-11 | 0.495 | 1.000000 | 0.407 | 0.978 | 0.573 |
| adder-00107-noise-11 | noise-11 | 0.459 | 1.000000 | 0.300 | 0.976 | 0.553 |
| adder-00165-noise-11 | noise-11 | 0.265 | 1.000000 | 0.362 | 0.989 | 0.720 |
| adder-00186-noise-11 | noise-11 | 0.195 | 1.000000 | 0.745 | 0.992 | 0.713 |
| adder-00203-noise-11 | noise-11 | 0.218 | 1.000000 | 0.309 | 0.987 | 0.659 |
| adder-00229-noise-11 | noise-11 | 0.349 | 1.000000 | 0.757 | 0.991 | 0.705 |
| adder-00249-noise-11 | noise-11 | 0.375 | 1.000000 | 0.678 | 0.993 | 0.730 |
| adder-00325-noise-10 | noise-10 | 0.225 | 1.000000 | 0.850 | 0.996 | 0.831 |
| adder-00344-noise-10 | noise-10 | 0.758 | 1.000000 | 0.385 | 0.959 | 0.505 |
| adder-00344-noise-11 | noise-11 | 0.509 | 1.000000 | 0.364 | 0.985 | 0.664 |
| adder-00385-noise-11 | noise-11 | 0.492 | 1.000000 | 0.360 | 0.958 | 0.514 |
| adder-00388-noise-11 | noise-11 | 0.300 | 1.000000 | 0.809 | 0.992 | 0.713 |
| adder-00419-noise-10 | noise-10 | 0.487 | 1.000000 | 0.500 | 0.950 | 0.506 |
| adder-00463-noise-11 | noise-11 | 0.227 | 1.000000 | 0.871 | 0.995 | 0.779 |
| adder-00475-noise-11 | noise-11 | 0.250 | 1.000000 | 0.264 | 0.990 | 0.705 |
| adder-00487-noise-11 | noise-11 | 0.382 | 1.000000 | 0.318 | 0.970 | 0.550 |
| adder-00497-noise-11 | noise-11 | 0.256 | 1.000000 | 0.800 | 0.992 | 0.707 |

synthetic_test: images with noise==0: ['particlelocseg-ladder-00010-noise-11']

experimental: images with noise==0: []

## Border ROI diagnostic (POST HOC; symmetric 4 px margin on predictions AND references)

| set | method | refs in ROI | TP | FP | FN | F1 | mean err |
|---|---|---|---|---|---|---|---|
| experimental | gaussian_only | 690/702 | 639 | 0 | 51 | 0.9616 | 0.2607 |
| experimental | raw | 690/702 | 665 | 2 | 25 | 0.9801 | 0.4125 |
| experimental | union | 690/702 | 667 | 1 | 23 | 0.9823 | 0.2743 |
| synthetic_test | gaussian_only | 15468/16488 | 14601 | 143 | 867 | 0.9666 | 0.4459 |
| synthetic_test | raw | 15468/16488 | 14418 | 4231 | 1050 | 0.8452 | 0.7235 |
| synthetic_test | union | 15468/16488 | 15045 | 4221 | 423 | 0.8663 | 0.4633 |

## Replication failures (Gaussian-only, F1 < 0.8): 145 of 5640

| image | noise | F1 | rank official_G | rank agreement | rank combined | rank raw_count |
|---|---|---|---|---|---|---|
| adder-00186-noise-11 | noise-11 | 0.195 | 1 | 4452 | 572 | 3958 |
| adder-00203-noise-11 | noise-11 | 0.218 | 16 | 5525 | 4672 | 5082 |
| adder-00325-noise-10 | noise-10 | 0.225 | 4 | 3651 | 544 | 1005 |
| adder-00463-noise-11 | noise-11 | 0.227 | 6 | 3433 | 474 | 1882 |
| adder-00475-noise-11 | noise-11 | 0.250 | 17 | 5562 | 5382 | 4409 |
| adder-00497-noise-11 | noise-11 | 0.256 | 7 | 4069 | 527 | 3594 |
| adder-00165-noise-11 | noise-11 | 0.265 | 18 | 5463 | 4280 | 4429 |
| adder-00388-noise-11 | noise-11 | 0.300 | 5 | 3993 | 536 | 3372 |
| adder-00229-noise-11 | noise-11 | 0.349 | 2 | 4373 | 570 | 3962 |
| adder-00249-noise-11 | noise-11 | 0.375 | 3 | 4826 | 728 | 3359 |
| adder-00487-noise-11 | noise-11 | 0.382 | 11 | 5515 | 5330 | 5305 |
| adder-00054-noise-11 | noise-11 | 0.406 | 15 | 5448 | 3797 | 5200 |
| adder-00107-noise-11 | noise-11 | 0.459 | 12 | 5527 | 5371 | 5260 |
| adder-00393-noise-11 | noise-11 | 0.459 | 36 | 5529 | 5187 | 5398 |
| adder-00419-noise-10 | noise-10 | 0.487 | 9 | 5323 | 2526 | 5285 |
| adder-00385-noise-11 | noise-11 | 0.492 | 10 | 5467 | 5023 | 5328 |
| adder-00095-noise-11 | noise-11 | 0.495 | 13 | 5428 | 3645 | 5323 |
| adder-00300-noise-11 | noise-11 | 0.503 | 28 | 5417 | 4604 | 5394 |
| adder-00344-noise-11 | noise-11 | 0.509 | 14 | 5461 | 5018 | 4713 |
| adder-00263-noise-11 | noise-11 | 0.533 | 73 | 5526 | 5413 | 5476 |
| adder-00321-noise-11 | noise-11 | 0.552 | 22 | 5409 | 4704 | 5400 |
| adder-00252-noise-11 | noise-11 | 0.553 | 23 | 5388 | 4399 | 5351 |
| adder-00463-noise-10 | noise-10 | 0.556 | 27 | 5425 | 4780 | 5367 |
| adder-00419-noise-11 | noise-11 | 0.559 | 29 | 5398 | 4347 | 5360 |
| adder-00150-noise-11 | noise-11 | 0.577 | 19 | 5508 | 5064 | 5309 |
| adder-00298-noise-11 | noise-11 | 0.580 | 32 | 5405 | 4670 | 5383 |
| adder-00401-noise-11 | noise-11 | 0.584 | 20 | 5446 | 5162 | 5378 |
| adder-00325-noise-11 | noise-11 | 0.590 | 21 | 5456 | 5158 | 5343 |
| adder-00487-noise-10 | noise-10 | 0.600 | 51 | 5588 | 5439 | 5495 |
| adder-00288-noise-11 | noise-11 | 0.604 | 45 | 5352 | 3465 | 5417 |
| adder-00301-noise-11 | noise-11 | 0.622 | 87 | 5397 | 4757 | 5454 |
| adder-00052-noise-11 | noise-11 | 0.627 | 25 | 5503 | 5192 | 5368 |
| adder-00198-noise-11 | noise-11 | 0.637 | 40 | 5528 | 4913 | 5438 |
| adder-00165-noise-10 | noise-10 | 0.644 | 41 | 5468 | 5339 | 5425 |
| adder-00497-noise-10 | noise-10 | 0.662 | 55 | 5367 | 4117 | 5395 |
| adder-00385-noise-10 | noise-10 | 0.667 | 24 | 5493 | 4661 | 5348 |
| adder-00301-noise-10 | noise-10 | 0.670 | 589 | 5391 | 5338 | 5531 |
| adder-00184-noise-11 | noise-11 | 0.683 | 44 | 5426 | 4127 | 5405 |
| adder-00203-noise-10 | noise-10 | 0.684 | 35 | 5327 | 3226 | 5406 |
| adder-00336-noise-11 | noise-11 | 0.685 | 284 | 5472 | 5444 | 5508 |
| adder-00170-noise-00 | noise-00 | 0.689 | 190 | 248 | 104 | 179 |
| adder-00170-noise-01 | noise-01 | 0.689 | 819 | 3402 | 1400 | 588 |
| adder-00170-noise-03 | noise-03 | 0.689 | 1857 | 3404 | 1481 | 589 |
| adder-00170-noise-02 | noise-02 | 0.703 | 1479 | 3403 | 1581 | 524 |
| adder-00153-noise-11 | noise-11 | 0.710 | 43 | 5432 | 5070 | 5412 |
| adder-00170-noise-11 | noise-11 | 0.714 | 941 | 5591 | 5619 | 5577 |
| adder-00487-noise-09 | noise-09 | 0.714 | 231 | 5610 | 5601 | 5630 |
| adder-00493-noise-11 | noise-11 | 0.717 | 1496 | 5462 | 5268 | 5477 |
| adder-00474-noise-10 | noise-10 | 0.723 | 2100 | 5379 | 5429 | 4347 |
| adder-00401-noise-10 | noise-10 | 0.727 | 470 | 5599 | 5524 | 5574 |
| adder-00474-noise-11 | noise-11 | 0.729 | 406 | 5601 | 5370 | 5619 |
| adder-00197-noise-11 | noise-11 | 0.731 | 108 | 5485 | 5518 | 5422 |
| adder-00048-noise-11 | noise-11 | 0.732 | 1464 | 5393 | 3890 | 5471 |
| adder-00474-noise-06 | noise-06 | 0.732 | 1381 | 4972 | 3742 | 2491 |
| adder-00301-noise-09 | noise-09 | 0.732 | 1313 | 4924 | 4277 | 5015 |
| adder-00190-noise-11 | noise-11 | 0.732 | 678 | 5546 | 5561 | 5488 |
| adder-00493-noise-10 | noise-10 | 0.735 | 1357 | 5484 | 5461 | 5565 |
| adder-00186-noise-10 | noise-10 | 0.736 | 34 | 5455 | 5276 | 5384 |
| adder-00239-noise-11 | noise-11 | 0.736 | 60 | 5483 | 5344 | 5445 |
| adder-00474-noise-09 | noise-09 | 0.738 | 1895 | 5361 | 4977 | 4724 |
| adder-00150-noise-10 | noise-10 | 0.744 | 46 | 5628 | 5585 | 5468 |
| adder-00217-noise-11 | noise-11 | 0.744 | 26 | 5406 | 4351 | 5372 |
| adder-00170-noise-04 | noise-04 | 0.745 | 1437 | 3650 | 2259 | 909 |
| adder-00170-noise-06 | noise-06 | 0.745 | 1215 | 4297 | 3751 | 1404 |
| adder-00151-noise-11 | noise-11 | 0.746 | 77 | 5597 | 5564 | 5479 |
| adder-00474-noise-00 | noise-00 | 0.747 | 113 | 1366 | 165 | 224 |
| adder-00474-noise-01 | noise-01 | 0.747 | 560 | 2519 | 814 | 346 |
| adder-00474-noise-02 | noise-02 | 0.747 | 927 | 3125 | 1243 | 499 |
| adder-00474-noise-03 | noise-03 | 0.747 | 1579 | 3660 | 2538 | 727 |
| adder-00474-noise-04 | noise-04 | 0.747 | 1926 | 4379 | 3314 | 1458 |
| adder-00474-noise-05 | noise-05 | 0.747 | 1517 | 5068 | 4800 | 2645 |
| adder-00474-noise-08 | noise-08 | 0.747 | 1886 | 5170 | 5077 | 2891 |
| adder-00301-noise-03 | noise-03 | 0.747 | 1466 | 3617 | 1785 | 4272 |
| adder-00301-noise-04 | noise-04 | 0.747 | 1250 | 3558 | 2260 | 4215 |
| adder-00276-noise-01 | noise-01 | 0.750 | 986 | 3578 | 540 | 614 |
| adder-00301-noise-06 | noise-06 | 0.754 | 1737 | 4056 | 3525 | 4381 |
| adder-00422-noise-11 | noise-11 | 0.755 | 2862 | 5536 | 5463 | 5567 |
| adder-00096-noise-11 | noise-11 | 0.756 | 30 | 5416 | 4292 | 5332 |
| adder-00472-noise-11 | noise-11 | 0.756 | 57 | 5474 | 5200 | 5418 |
| adder-00189-noise-11 | noise-11 | 0.757 | 5203 | 4664 | 4144 | 5117 |
| adder-00344-noise-10 | noise-10 | 0.758 | 8 | 5444 | 4769 | 5232 |
| adder-00444-noise-11 | noise-11 | 0.759 | 65 | 5364 | 4215 | 5402 |
| adder-00301-noise-00 | noise-00 | 0.761 | 171 | 1736 | 433 | 3289 |
| adder-00301-noise-01 | noise-01 | 0.761 | 846 | 3005 | 535 | 3839 |
| adder-00301-noise-02 | noise-02 | 0.761 | 1930 | 3203 | 1166 | 4136 |
| adder-00301-noise-07 | noise-07 | 0.761 | 2066 | 3867 | 3168 | 4330 |
| adder-00281-noise-04 | noise-04 | 0.761 | 4786 | 3680 | 2600 | 5119 |
| adder-00281-noise-09 | noise-09 | 0.762 | 5382 | 4331 | 4540 | 5273 |
| adder-00467-noise-11 | noise-11 | 0.762 | 265 | 5363 | 4916 | 5478 |
| adder-00474-noise-07 | noise-07 | 0.762 | 1533 | 5195 | 5271 | 3251 |
| adder-00170-noise-09 | noise-09 | 0.763 | 1956 | 4969 | 4705 | 2296 |
| adder-00411-noise-11 | noise-11 | 0.764 | 151 | 5326 | 5094 | 5411 |
| adder-00153-noise-10 | noise-10 | 0.764 | 31 | 5385 | 4218 | 5381 |
| adder-00423-noise-11 | noise-11 | 0.765 | 367 | 5590 | 5546 | 5589 |
| adder-00436-noise-10 | noise-10 | 0.765 | 2684 | 5344 | 5141 | 3446 |
| adder-00276-noise-00 | noise-00 | 0.765 | 263 | 2518 | 429 | 316 |
| adder-00276-noise-03 | noise-03 | 0.765 | 2472 | 3659 | 1719 | 704 |
| adder-00436-noise-11 | noise-11 | 0.767 | 3659 | 5602 | 5616 | 5633 |
| adder-00178-noise-11 | noise-11 | 0.767 | 4528 | 5553 | 5548 | 5583 |
| adder-00301-noise-05 | noise-05 | 0.768 | 1175 | 3451 | 2366 | 4329 |
| adder-00288-noise-10 | noise-10 | 0.768 | 546 | 5341 | 4930 | 5449 |
| adder-00139-noise-11 | noise-11 | 0.769 | 679 | 5570 | 5577 | 5515 |
| adder-00403-noise-00 | noise-00 | 0.769 | 319 | 3454 | 481 | 3575 |
| adder-00403-noise-03 | noise-03 | 0.769 | 2794 | 3771 | 2277 | 3780 |
| adder-00226-noise-11 | noise-11 | 0.770 | 107 | 5343 | 4431 | 5470 |
| adder-00170-noise-05 | noise-05 | 0.771 | 1385 | 3950 | 3109 | 1238 |
| adder-00170-noise-07 | noise-07 | 0.771 | 1205 | 4126 | 2301 | 1239 |
| adder-00060-noise-11 | noise-11 | 0.775 | 53 | 5427 | 5133 | 5431 |
| adder-00281-noise-02 | noise-02 | 0.775 | 3386 | 3198 | 1346 | 4955 |
| adder-00403-noise-09 | noise-09 | 0.778 | 3549 | 4555 | 2198 | 4765 |
| adder-00498-noise-10 | noise-10 | 0.778 | 3471 | 4543 | 3167 | 4727 |
| adder-00165-noise-08 | noise-08 | 0.780 | 384 | 4853 | 4041 | 3811 |
| adder-00276-noise-02 | noise-02 | 0.780 | 1637 | 3450 | 1450 | 424 |
| adder-00281-noise-00 | noise-00 | 0.781 | 1067 | 3085 | 473 | 4889 |
| adder-00094-noise-11 | noise-11 | 0.781 | 3888 | 5135 | 4953 | 4183 |
| adder-00419-noise-05 | noise-05 | 0.781 | 689 | 4064 | 3764 | 1704 |
| adder-00419-noise-09 | noise-09 | 0.782 | 344 | 5516 | 5541 | 5541 |
| adder-00403-noise-11 | noise-11 | 0.783 | 2848 | 5389 | 4549 | 5503 |
| adder-00170-noise-08 | noise-08 | 0.784 | 1990 | 5087 | 4750 | 3137 |
| adder-00105-noise-11 | noise-11 | 0.784 | 4795 | 5331 | 5479 | 4899 |
| adder-00403-noise-02 | noise-02 | 0.785 | 2387 | 3588 | 1732 | 3576 |
| adder-00281-noise-11 | noise-11 | 0.786 | 5553 | 4927 | 4118 | 5326 |
| adder-00301-noise-08 | noise-08 | 0.787 | 1697 | 4384 | 4238 | 4940 |
| adder-00170-noise-10 | noise-10 | 0.788 | 1329 | 4707 | 4983 | 2194 |
| adder-00449-noise-11 | noise-11 | 0.788 | 3045 | 5082 | 4098 | 2888 |
| adder-00482-noise-11 | noise-11 | 0.789 | 52 | 5582 | 5504 | 5456 |
| adder-00087-noise-11 | noise-11 | 0.790 | 4424 | 5051 | 4453 | 4855 |
| adder-00299-noise-11 | noise-11 | 0.791 | 721 | 5457 | 5147 | 5461 |
| adder-00281-noise-01 | noise-01 | 0.791 | 2748 | 3042 | 805 | 4975 |
| adder-00281-noise-07 | noise-07 | 0.791 | 5198 | 3674 | 3562 | 5149 |
| adder-00080-noise-11 | noise-11 | 0.792 | 3107 | 5488 | 5483 | 5551 |
| adder-00218-noise-11 | noise-11 | 0.792 | 50 | 5572 | 5538 | 5388 |
| adder-00419-noise-04 | noise-04 | 0.792 | 531 | 3809 | 3076 | 1703 |
| adder-00471-noise-11 | noise-11 | 0.793 | 4242 | 5509 | 5343 | 5527 |
| adder-00370-noise-10 | noise-10 | 0.793 | 4558 | 4257 | 3527 | 5020 |
| adder-00165-noise-09 | noise-09 | 0.794 | 375 | 5489 | 5341 | 5593 |
| adder-00231-noise-11 | noise-11 | 0.794 | 56 | 5540 | 5411 | 5389 |
| adder-00325-noise-09 | noise-09 | 0.794 | 33 | 5547 | 5558 | 5374 |
| adder-00106-noise-11 | noise-11 | 0.795 | 63 | 5507 | 5019 | 5403 |
| adder-00281-noise-10 | noise-10 | 0.795 | 5393 | 4334 | 3984 | 5303 |
| adder-00114-noise-11 | noise-11 | 0.796 | 4498 | 5357 | 5509 | 4570 |
| adder-00461-noise-11 | noise-11 | 0.796 | 1211 | 5476 | 5446 | 5442 |
| adder-00419-noise-07 | noise-07 | 0.796 | 506 | 4887 | 4718 | 2800 |
| adder-00403-noise-07 | noise-07 | 0.798 | 2359 | 4036 | 2108 | 4055 |
| adder-00281-noise-08 | noise-08 | 0.798 | 5273 | 4226 | 3341 | 5231 |

Scene variation (final, replication): `{"f1_min": 0.7385159010600707, "f1_median": 0.9708685388301617, "f1_max": 1.0, "err_min": 0.3368287538075473, "err_median": 0.46831206564772854, "err_max": 0.6109150308820067, "n_scenes_with_failure": 72}`; cross-view: `{'n_raw': 426390, 'n_gaussian': 323081, 'n_matched': 309560, 'n_raw_only': 116830, 'n_gaussian_only': 13521}`
