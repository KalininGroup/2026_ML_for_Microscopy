## Three-way comparison

| Input | Method | Median ms | Range ms | EPE px | Strain RMSE | Finite gauge coverage |
|---|---|---:|---:|---:|---:|---:|
| BMP · standard | CNN | 836.4 | 825.9–842.8 | 1.17991 | 0.0039121 | 100.00% |
| BMP · standard | Hybrid | 2204.5 | 2159.0–2239.3 | 1.11286 | 0.0038712 | 100.00% |
| BMP · standard | Affine | 1391.7 | 1369.3–1473.9 | 3.97855 | 0.0051682 | 100.00% |
| BMP · filtered | CNN | 827.1 | 824.2–837.8 | 1.17991 | 0.0039121 | 100.00% |
| BMP · filtered | Hybrid | 2381.1 | 2365.1–2426.5 | 0.94207 | 0.0023953 | 100.00% |
| BMP · filtered | Affine | 1855.8 | 1823.4–1959.4 | 0.96692 | 0.0024547 | 100.00% |
| TIFF · standard | CNN | 2580.4 | 2558.2–2618.8 | 0.08988 | 0.0001976 | 100.00% |
| TIFF · standard | Hybrid | 4881.8 | 4843.2–4931.7 | 0.02900 | 0.0000737 | 100.00% |
| TIFF · standard | Affine | 3054.4 | 3014.0–3148.0 | 1.14473 | 0.0026738 | 100.00% |
| Simulated · ROI | CNN | 87.1 | 86.7–88.2 | 0.01271 | 0.0000551 | 96.28% |
| Simulated · ROI | Hybrid | 133.2 | 127.6–139.8 | 0.01734 | 0.0000840 | 96.25% |
| Simulated · ROI | Affine | 84.5 | 69.7–110.8 | 0.57764 | 0.0040822 | 96.52% |
| Simulated · full | CNN | 777.0 | 742.3–875.6 | 0.01038 | 0.0000459 | 98.99% |
| Simulated · full | Hybrid | 1363.5 | 1311.5–1466.6 | 0.01210 | 0.0000552 | 98.99% |
| Simulated · full | Affine | 1143.6 | 678.4–1334.2 | 1.09566 | 0.0030479 | 99.15% |

## Additional classical initialization check

A separate run uses pyramidal Lucas–Kanade at 16 px pitch, median consensus and interpolation to 10 px to seed the same affine solver. This is a sensitivity test for the choice of initial guess. It includes the cost of LK, uses three repeats per experimental condition and one evaluation per synthetic pair. It ran separately after the main study and uses its own valid intersection with the comparator.

| Input | Method | Median ms | Range ms | EPE px | Strain RMSE | Finite gauge coverage |
|---|---|---:|---:|---:|---:|---:|
| BMP · standard | LK + Affine | 1256.6 | 1255.5–1311.5 | 0.87634 | 0.0023042 | 100.00% |
| BMP · filtered | LK + Affine | 1726.7 | 1669.6–1734.7 | 0.93928 | 0.0023693 | 100.00% |
| TIFF · standard | LK + Affine | 2615.4 | 2584.5–2766.0 | 0.03943 | 0.0001159 | 100.00% |
| Simulated · ROI | LK + Affine | 68.6 | 64.5–81.5 | 0.01819 | 0.0000876 | 96.25% |
| Simulated · full | LK + Affine | 752.1 | 672.1–879.6 | 0.06609 | 0.0017191 | 99.03% |
