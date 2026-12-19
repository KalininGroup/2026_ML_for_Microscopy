import numpy as np, inspect
import skimage
from skimage import registration, feature
from scipy import ndimage as ndi
print(skimage.__version__)
print(inspect.signature(registration.phase_cross_correlation))
rng = np.random.default_rng(0)
base = ndi.gaussian_filter(rng.normal(size=(300, 300)), 3)
A = base[50:250, 50:250]
# B: same content but a feature at (r, c) in A appears at (r+3, c-2) in B
B = base[47:247, 52:252]
s = registration.phase_cross_correlation(A, B, upsample_factor=10, normalization=None)
print("A,B", s[0], s[1])
s = registration.phase_cross_correlation(B, A, upsample_factor=10, normalization=None)
print("B,A", s[0], s[1])
