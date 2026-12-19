import matplotlib
matplotlib.use('qtagg')
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
import numpy as np 
import matplotlib.pyplot as plt

dif = np.load("../data/mystery-A/diffraction_au.npz")
im = np.array(dif['pattern'])
print(type(dif))

fig, ax = plt.subplots(1, 2)

ax[0].imshow(np.log(im + 1))
ax[0].axis('off')

image_max = ndi.maximum_filter(im, size=20, mode='constant')
coordinates = peak_local_max(im, min_distance=20)

ax[1].imshow(np.log(im + 1))
ax[1].plot(coordinates[:,1], coordinates[:,0])
ax[1].axis('off')
plt.show()
