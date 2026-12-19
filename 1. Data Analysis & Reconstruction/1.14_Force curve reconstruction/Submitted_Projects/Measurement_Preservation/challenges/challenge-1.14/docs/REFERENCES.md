# References and sources — Challenge 1.14

## Official challenge sources (verified accessible 2026-12-17)
1. KalininGroup, *2026_ML_for_Microscopy*, Challenge 1.14 "Force curve reconstruction" README (Héctor Corte-León, Hans Gunstheimer, Nanosurf). GitHub: https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.14_Force%20curve%20reconstruction (local copy `../execution-tracking/official/1.14_README.md`). Repository reports MIT licence.
2. Official dataset folder linked in the README: https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs (shared folder shown as "Polzmer WMNMA"; 9 NHF files; 4,947,850,798 bytes verified; accessed 2026-12-17).
3. Nanosurf Python package documentation: https://pypi.org/project/nanosurf/ (version 2.0.7 installed; includes `nanosurf.utils.io.nhf_reader`, MIT licence header). Used as independent reader cross-check.
4. NSFopen documentation: https://pypi.org/project/NSFopen/ (version 2.5.1 installed; `NSFopen.read` used for calibrated image/NMA curve access).

## Methods / software references (standard literature; not re-derived here)
5. Fritsch, F. N. and Carlson, R. E. (1980). Monotone piecewise cubic interpolation. *SIAM Journal on Numerical Analysis* 17(2), 238–246. (PCHIP shape-preserving Hermite interpolation.)
6. Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed. Springer. (Low-rank PCA reconstruction.)
7. Golub, G. H. and Van Loan, C. F. (2013). *Matrix Computations*, 4th ed. Johns Hopkins University Press. (QR factorization with column pivoting; D-optimal row selection.)
8. SciPy documentation for `scipy.interpolate.PchipInterpolator`, `scipy.interpolate.CubicSpline` and `scipy.linalg.qr`: https://docs.scipy.org/doc/scipy/ (versions pinned in `requirements.txt`).

## Note on dataset citation
The dataset folder page does not provide a separate preferred citation or licence text. Cite the official challenge and dataset folder/links above; raw data are not redistributed here. No references or metadata were invented.
