| lens | representation | preprocessing | PCA input | k | algorithm | silhouette | subsample ARI | generalisation ARI | ARI with occupied-state set | smallest cluster | noise |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A. original screen (canonical, stable, >=1% clusters, ranked by silhouette) | primary:F3 | canonical | pc3 (3) | 10 | kmeans | 0.850 | 0.990 | 0.992 | 0.962 | 1.2% | 0.000 |
| A. original screen (canonical, stable, >=1% clusters, ranked by silhouette) | primary:F3 | canonical | pc3 (3) | 8 | ward | 0.842 | 0.958 | 0.967 | 0.962 | 1.2% | 0.000 |
| A. original screen (canonical, stable, >=1% clusters, ranked by silhouette) | primary:F3 | canonical | pc3 (3) | 6 | gmm | 0.839 | 1.000 | 1.000 | 0.962 | 1.2% | 0.000 |
| B. label-independent (F1 only: no DC-MSS input) | primary:F1 | canonical | all (6) | 2 | hdbscan | 0.689 | 1.000 | 1.000 | 0.423 | 22.6% | 0.296 |
| B. label-independent (F1 only: no DC-MSS input) | primary:F1 | canonical_weighted | all (6) | 2 | hdbscan | 0.689 | 1.000 | 1.000 | 0.423 | 22.6% | 0.296 |
| B. label-independent (F1 only: no DC-MSS input) | primary:F1 | canonical_weighted | pc3 (3) | 2 | hdbscan | 0.643 | 0.995 | 0.994 | 0.423 | 24.5% | 0.176 |
| C. best generalisation to an unseen well | extended:F1+F3 | canonical | all (26) | 3 | hdbscan | 0.492 | 1.000 | 1.000 | 0.912 | 11.2% | 0.252 |
| C. best generalisation to an unseen well | extended:F1+F3 | canonical_weighted | all (26) | 3 | hdbscan | 0.477 | 1.000 | 1.000 | 0.912 | 10.9% | 0.261 |
| C. best generalisation to an unseen well | extended:F3 | canonical | all (15) | 3 | hdbscan | 0.484 | 1.000 | 1.000 | 0.867 | 11.4% | 0.211 |
| D. least redundant with the DC-MSS occupied-state set | primary:F1 | canonical_weighted | pc3 (3) | 2 | kmeans | 0.552 | 0.994 | 0.996 | 0.423 | 34.8% | 0.000 |
| D. least redundant with the DC-MSS occupied-state set | primary:F1 | canonical_weighted | pc3 (3) | 2 | gmm | 0.501 | 0.991 | 0.995 | 0.423 | 43.7% | 0.000 |
| D. least redundant with the DC-MSS occupied-state set | primary:F1 | canonical_weighted | all (6) | 2 | kmeans | 0.521 | 0.994 | 0.996 | 0.423 | 34.8% | 0.000 |
| E. density-based, noise below 15% | primary:F2+F3 | reduced | pc90 (6) | 9 | hdbscan | 0.698 | 1.000 | 1.000 | - | 1.0% | 0.067 |
| E. density-based, noise below 15% | primary:F2+F3 | reduced | pc3 (3) | 7 | hdbscan | 0.829 | 1.000 | 1.000 | 0.959 | 1.2% | 0.027 |
| F. most parsimonious (<=3 components) | primary:F3 | canonical_weighted | pc3 (3) | 6 | gmm | 0.839 | 1.000 | 1.000 | 0.962 | 1.2% | 0.000 |
| F. most parsimonious (<=3 components) | primary:F3 | canonical | pc3 (3) | 6 | gmm | 0.839 | 1.000 | 1.000 | 0.962 | 1.2% | 0.000 |
| G. robust (median/IQR) scaling | extended:F1+F3 | robust | pc3 (3) | 2 | ward | 0.852 | - | - | 0.787 | 0.6% | 0.000 |
| G. robust (median/IQR) scaling | extended:F2 | robust | pc3 (3) | 2 | kmeans | 0.840 | - | - | 0.818 | 6.6% | 0.000 |
| H. block-weighted fingerprints | primary:F1+F3 | canonical_weighted | all (15) | 3 | hdbscan | 0.552 | 1.000 | 1.000 | 0.897 | 12.2% | 0.188 |
| H. block-weighted fingerprints | extended:F3 | canonical_weighted | all (15) | 3 | hdbscan | 0.484 | 1.000 | 1.000 | 0.867 | 11.4% | 0.211 |
| I. redundancy-reduced manifest | primary:F1+F2+F3 | reduced | all (20) | 5 | gmm | 0.510 | 1.000 | 1.000 | 0.917 | 3.3% | 0.000 |
| I. redundancy-reduced manifest | primary:F2+F3 | reduced | pc90 (6) | 9 | hdbscan | 0.698 | 1.000 | 1.000 | - | 1.0% | 0.067 |
| J. Approach B (independent PCA, then concatenation) | primary:F2+F3 | approachB_fixed3 | fixed3 (6) | 8 | hdbscan | 0.834 | - | - | - | 1.2% | 0.059 |
| J. Approach B (independent PCA, then concatenation) | primary:F2+F3 | approachB_fixed3_weighted | fixed3 (6) | 8 | hdbscan | 0.834 | - | - | - | 1.2% | 0.059 |
| K. 90% variance component count | primary:F2+F3 | reduced | pc90 (6) | 9 | hdbscan | 0.698 | 1.000 | 1.000 | - | 1.0% | 0.067 |
| K. 90% variance component count | extended:F2+F3 | reduced | pc90 (9) | 4 | hdbscan | 0.584 | 1.000 | 1.000 | - | 5.6% | 0.164 |
| L. contains a rare cluster (<1%) - for investigation, not automatically accepted | primary:F2+F3 | reduced | pc90 (6) | 9 | hdbscan | 0.698 | 1.000 | 1.000 | - | 1.0% | 0.067 |
| L. contains a rare cluster (<1%) - for investigation, not automatically accepted | primary:F2+F3 | canonical_weighted | all (16) | 10 | hdbscan | 0.677 | 1.000 | 1.000 | 0.951 | 0.9% | 0.056 |
| L. contains a rare cluster (<1%) - for investigation, not automatically accepted | primary:F2+F3 | reduced | all (15) | 9 | kmeans | 0.642 | 0.999 | 0.988 | 0.951 | 1.0% | 0.000 |