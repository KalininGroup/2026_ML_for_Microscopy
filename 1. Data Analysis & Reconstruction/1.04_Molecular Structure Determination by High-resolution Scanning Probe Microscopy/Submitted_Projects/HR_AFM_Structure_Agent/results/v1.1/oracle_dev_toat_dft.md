# v1.1 physics oracle on dev TOAT cases (no API calls, dev only)

NCC = best normalised cross-correlation over rotation/mirror, matched Å scale; best of 3 tip heights (6.9/7.2/7.6 Å). `es` = v1.0 default (Gasteiger point charges, monopole tip q = -0.05 e); `lj` = LJ only. `dft` = DFT geometry + B3LYP/def2-SVP ESP charges incl. halogen sigma-hole extra points (charge-only), same tip.

| case | mode | truth | triphenylene | TOAT (no halogens) | agent dev answer | truth rank |
|---|---|---|---|---|---|---|
| TOAT_exp-182 | es | 0.450 | 0.518 | (duplicate or no DFT) | (duplicate or no DFT) | 2 of 2 |
| TOAT_exp-182 | lj | 0.488 | 0.484 | (duplicate or no DFT) | (duplicate or no DFT) | 1 of 2 |
| TOAT_exp-182 | dft | 0.454 | 0.559 | (duplicate or no DFT) | (duplicate or no DFT) | 2 of 2 |
| TOAT_exp-183 | es | 0.465 | 0.524 | (duplicate or no DFT) | (duplicate or no DFT) | 2 of 2 |
| TOAT_exp-183 | lj | 0.504 | 0.490 | (duplicate or no DFT) | (duplicate or no DFT) | 1 of 2 |
| TOAT_exp-183 | dft | 0.469 | 0.560 | (duplicate or no DFT) | (duplicate or no DFT) | 2 of 2 |
| TOAT-Cl-2Br-412 | es | 0.447 | 0.416 | 0.465 | 0.477 | 3 of 4 |
| TOAT-Cl-2Br-412 | lj | 0.515 | 0.451 | 0.440 | 0.471 | 1 of 4 |
| TOAT-Cl-2Br-412 | dft | 0.448 | 0.423 | 0.504 | (duplicate or no DFT) | 2 of 3 |
| TOAT-Cl-2Br-415 | es | 0.442 | 0.417 | 0.465 | 0.477 | 3 of 4 |
| TOAT-Cl-2Br-415 | lj | 0.508 | 0.452 | 0.439 | 0.470 | 1 of 4 |
| TOAT-Cl-2Br-415 | dft | 0.444 | 0.424 | 0.504 | (duplicate or no DFT) | 2 of 3 |

## Per-site side groups, TOAT-Cl-2Br dev (other sites at the reference groups)

| case | mode | site | ref | best | wins at heights | NCC H | NCC Cl | NCC Br | NCC CH3 | NCC OH |
|---|---|---|---|---|---|---|---|---|---|---|
| TOAT-Cl-2Br-412 | es | A (ref Cl) | Cl | OH | 2/3 | 0.426 | 0.447 | 0.462 | 0.448 | 0.476 |
| TOAT-Cl-2Br-412 | es | B/C (ref Br, mirror-equivalent) | Br | OH | 3/3 | 0.468 | 0.461 | 0.447 | 0.467 | 0.487 |
| TOAT-Cl-2Br-412 | lj | A (ref Cl) | Cl | OH | 2/3 | 0.479 | 0.515 | 0.537 | 0.499 | 0.548 |
| TOAT-Cl-2Br-412 | lj | B/C (ref Br, mirror-equivalent) | Br | OH | 3/3 | 0.526 | 0.528 | 0.515 | 0.524 | 0.555 |
| TOAT-Cl-2Br-412 | dft | A (ref Cl) | Cl | OH | 3/3 | 0.422 | 0.448 | 0.458 | 0.477 | 0.496 |
| TOAT-Cl-2Br-412 | dft | B/C (ref Br, mirror-equivalent) | Br | OH | 3/3 | 0.464 | 0.466 | 0.448 | 0.496 | 0.501 |
| TOAT-Cl-2Br-415 | es | A (ref Cl) | Cl | OH | 3/3 | 0.424 | 0.442 | 0.456 | 0.442 | 0.472 |
| TOAT-Cl-2Br-415 | es | B/C (ref Br, mirror-equivalent) | Br | OH | 3/3 | 0.464 | 0.455 | 0.442 | 0.461 | 0.482 |
| TOAT-Cl-2Br-415 | lj | A (ref Cl) | Cl | OH | 2/3 | 0.476 | 0.508 | 0.531 | 0.494 | 0.543 |
| TOAT-Cl-2Br-415 | lj | B/C (ref Br, mirror-equivalent) | Br | OH | 3/3 | 0.522 | 0.521 | 0.508 | 0.517 | 0.550 |
| TOAT-Cl-2Br-415 | dft | A (ref Cl) | Cl | OH | 3/3 | 0.419 | 0.444 | 0.453 | 0.472 | 0.492 |
| TOAT-Cl-2Br-415 | dft | B/C (ref Br, mirror-equivalent) | Br | OH | 3/3 | 0.461 | 0.460 | 0.444 | 0.492 | 0.497 |
