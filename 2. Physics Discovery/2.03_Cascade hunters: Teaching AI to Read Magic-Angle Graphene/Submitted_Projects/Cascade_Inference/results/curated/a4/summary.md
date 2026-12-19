# Curated Aggregate Results — Assignment `a4`

All records share dataset revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, protocol `cascade-v1`, lock SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`, and public theory digest `a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a`. No row-level predictions or raw maps are included.

## 1. Canonical Synthetic Tuning Split (`n = 60`, `20 / level`, `inputs_sha256 = 569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286`)

| Look | Spec | Role | Seed | Run ID | Easy Exact / Near | Med Exact / Near | Hard Exact / Near | Hard `\|dtheta\|` (deg) | Hard `\|deps\|` | Weighted `S` | `Delta S` vs Base | Worker (s) |
| ---: | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `baseline/official` | Reference | 0 | `20261217T090332Z-60485401ec004768b72d8db323cea438` | 0.85 / 1.00 | 0.80 / 1.00 | 0.60 / 0.65 | 0.0170 | 0.050 | **0.8250** | 0.0000 | 7.41 |
| **2** | **`a4/direct`** | **Eligible (Selected)** | **31** | `20261217T091213Z-57ed77c0c7194bdab200a3a31ec62997` | **1.00 / 1.00** | **1.00 / 1.00** | **0.90 / 1.00** | **0.0020** | **0.000** | **1.0000** | **+0.1750** | **3.21** |
| 3 | `a4/augmented` | Eligible | 31 | `20261217T091228Z-8f5e1317e3354f598cb8e13131e6e82f` | 1.00 / 1.00 | 1.00 / 1.00 | 0.90 / 1.00 | 0.0020 | 0.000 | **1.0000** | +0.1750 | 3.38 |
| 4 | `a4/joint` | Eligible | 31 | `20261217T091241Z-f81f87dc20234a64a5b8bd782a881670` | 1.00 / 1.00 | 1.00 / 1.00 | 0.90 / 1.00 | 0.0020 | 0.000 | **1.0000** | +0.1750 | 3.01 |
| 5 | `a4/regression` | Eligible | 31 | `20261217T091255Z-5a564e1b64e04ee19b0c0b9cf60c3efb` | 0.00* / 1.00 | 0.05* / 1.00 | 0.05* / 1.00 | 0.0017 | 0.060 | **1.0000** | +0.1750 | 3.14 |
| 6 | `a4/representation` | Diagnostic | 31 | `20261217T091307Z-0a7e87526bff437fa3ca10ab17ee0715` | 1.00 / 1.00 | 1.00 / 1.00 | 0.85 / 1.00 | 0.0030 | 0.000 | **1.0000** | +0.1750 | 3.07 |
| 7 | `a4/repeat` | Diagnostic | 73 | `20261217T091521Z-c5f406ccecd84ed29d31280419617bc6` | 1.00 / 1.00 | 1.00 / 1.00 | 0.90 / 1.00 | 0.0020 | 0.000 | **1.0000** | +0.1750 | 3.21 |

*\*`a4/regression` emits continuous clipped `(theta, eps)` without grid snapping. Paired bootstrap CIs on `tune` / `holdout` are deferred to the lead.*

## 2. Nested Direct Learning Curve on `[12000, 12240)` (`n = 240`, `80 / level`, Run `f40c23326af94f82ab01ba8a5a7c3a95`)

| Unique Parents `N` | Classes Seen | Easy Near | Med Near | Hard Near | Weighted `S` | Hard `\|dtheta\|` (deg) | Hard `\|deps\|` | Ridge Ref `S` | Cum Gen (s) | Fit (s) | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | 68 / 86 | 0.850 | 0.850 | 0.500 | 0.6750 | 0.0200 | 0.900 | 0.7313 | 4.24 | 1.22 | 370.6 |
| 516 | 86 / 86 | 1.000 | 1.000 | 0.838 | 0.9188 | 0.0060 | 0.363 | 0.9083 | 16.89 | 2.40 | 370.6 |
| 1,032 | 86 / 86 | 1.000 | 0.988 | 0.950 | 0.9708 | 0.0050 | 0.175 | 0.9438 | 32.66 | 4.49 | 370.6 |
| 2,064 | 86 / 86 | 1.000 | 1.000 | 0.950 | 0.9750 | 0.0018 | 0.025 | 0.9458 | 70.17 | 9.30 | 405.5 |
| **4,128** | **86 / 86** | **1.000** | **1.000** | **0.988** | **0.9938** | **0.0010** | **0.000** | **0.9521** | **140.21** | **17.58** | **608.6** |

## 3. Post-Selection Training-Only Diagnostics on `[36000, 36240)` (`n = 240`, Run `0c198ef45b3d4da89c88a8a222848000`)

| Diagnostic Contrast / Audit | Result | Uncertainty / Comparison |
| --- | --- | --- |
| `a4/direct` vs `baseline/official` (`n=240`) | `1.0000` vs `0.8833` (`Delta S = +0.1167`) | Paired 95% CI `[+0.0708, +0.1646]`; template-grouped (82 groups) `[+0.0720, +0.1666]` |
| Label permutation (`seed=4103`, `N=120 / 4128`) | `S = 0.0396` / `0.0583` | Training-prior constant predictor `S = 0.0396` (**PASS**: zero shortcut) |
| Combined OOR shift (`|b| in [0.35,0.60] V, |a| in [0.02,0.04], |d| in [0.40,0.75] mV`) | `dir 0.9875`, `aug 0.9875`, `jnt 0.9813` | `aug - dir = 0.0000` `[-0.0188, +0.0188]`; `jnt - aug = -0.0063` `[-0.0188, 0.0000]` |
| Resolution blur (`+1.5 mV, +0.8 V`) | `dir 0.9750`, `aug 0.9875`, `jnt 0.9875` | `aug - dir = +0.0125` `[0.0000, +0.0313]`; flips `0.050 -> 0.037 -> 0.029` |
| Narrower support (`\|V_g\| <= 21.0 V`) | `dir 0.8750`, `aug 0.8875`, `jnt 0.9000` | `jnt - dir = +0.0250` `[-0.0125, +0.0625]`; flips `0.233 -> 0.217 -> 0.204` |
| Artificial one-side mask (`V_g < 0` withheld) | `dir 0.9167`, `aug 0.9167`, `jnt 0.9167` | Flips `0.129 / 0.117 / 0.113` (artificial check due to mirror symmetry) |
| Auxiliary `(b, a, d)` recovery (`joint`, OOR) | `R^2 = 0.9766 / 0.9567 / 0.9782` | RMSE vs zero: `0.073/0.479 V`, `0.0064/0.0308`, `0.085/0.583 mV` |
| Temperature calibration (`direct`, clean / OOR) | NLL `0.074 -> 0.019` / `0.138 -> 0.065` | Brier `0.0104` / `0.0314`; ECE `0.0095` / `0.0192` (`T = 0.4373`) |
| H4 unseen angle `theta = 1.06 deg` (`n = 59`) | Held-out reg near **`1.000`**, `\|dth\| = 0.0058 deg` | Constant baseline near `0.136`, `\|dth\| = 0.0150 deg`, `\|deps\| = 1.948` vs `0.093` |
| Profile transfer (train w/o `mixed`, eval `mixed` `n=60`) | No-mixed `S = 0.9250` vs full `1.0000` | `Delta S = -0.0750` `[-0.1500, 0.0000]` (Easy/Med `1.000`, Hard `0.850`) |
