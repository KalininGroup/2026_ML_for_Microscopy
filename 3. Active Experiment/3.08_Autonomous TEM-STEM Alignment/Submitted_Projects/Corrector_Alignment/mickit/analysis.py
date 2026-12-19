# basic image / spectrum tools that come up in almost every microscopy problem
import numpy as np
from scipy import ndimage
from skimage import filters, feature, measure, restoration
from sklearn.decomposition import PCA, NMF
from sklearn.cluster import KMeans


def plane_level(img):
    # subtract best-fit plane (AFM height images are always tilted)
    ny, nx = img.shape
    Y, X = np.mgrid[:ny, :nx]
    A = np.c_[X.ravel(), Y.ravel(), np.ones(X.size)]
    c, *_ = np.linalg.lstsq(A, img.ravel(), rcond=None)
    return img - (A @ c).reshape(img.shape)


def line_level(img, order=1):
    # per-row polynomial removal, fixes scan line offsets
    out = np.empty_like(img, dtype=float)
    x = np.arange(img.shape[1])
    for i, row in enumerate(img):
        out[i] = row - np.polyval(np.polyfit(x, row, order), x)
    return out


def fft_mag(img):
    F = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    return np.log1p(np.abs(F))


def denoise(img, method="nlm"):
    im = (img - img.min()) / (np.ptp(img) + 1e-12)
    if method == "nlm":
        sigma = restoration.estimate_sigma(im)
        out = restoration.denoise_nl_means(im, h=0.8 * sigma, sigma=sigma, patch_size=5, patch_distance=6)
    elif method == "tv":
        out = restoration.denoise_tv_chambolle(im, weight=0.1)
    else:
        out = ndimage.gaussian_filter(im, 1)
    return out * np.ptp(img) + img.min()


def find_atoms(img, sigma=1.5, min_dist=3, thresh=0.3):
    # bright peaks -> (row, col) array. works for HAADF columns and AFM blobs
    im = ndimage.gaussian_filter(img.astype(float), sigma)
    im = (im - im.min()) / (np.ptp(im) + 1e-12)
    return feature.peak_local_max(im, min_distance=min_dist, threshold_abs=thresh)


def refine_atoms(img, pts, r=3):
    # center of mass in a small window around each peak
    out = []
    for y, x in pts:
        y0, y1, x0, x1 = max(y - r, 0), y + r + 1, max(x - r, 0), x + r + 1
        w = img[y0:y1, x0:x1].astype(float)
        w = w - w.min()
        cy, cx = ndimage.center_of_mass(w)
        out.append((y0 + cy, x0 + cx))
    return np.array(out)


def segment(img, n=None):
    # otsu for two phases, kmeans on intensity otherwise
    if n is None or n == 2:
        return (img > filters.threshold_otsu(img)).astype(int)
    km = KMeans(n_clusters=n, n_init=10, random_state=0).fit(img.reshape(-1, 1))
    return km.labels_.reshape(img.shape)


def particles(mask, px=1.0):
    lab = measure.label(mask)
    props = measure.regionprops(lab)
    d = np.array([p.equivalent_diameter_area for p in props]) * px
    return lab, d


def unmix(cube, n=4, method="pca"):
    # cube is (ny, nx, ne). returns maps (ny, nx, n) and components (n, ne)
    ny, nx, ne = cube.shape
    X = cube.reshape(-1, ne)
    if method == "nmf":
        m = NMF(n_components=n, init="nndsvda", max_iter=500, random_state=0)
        W = m.fit_transform(np.clip(X, 0, None))
    else:
        m = PCA(n_components=n)
        W = m.fit_transform(X)
    return W.reshape(ny, nx, n), m.components_


def cluster_spectra(spectra, k=3, n_pca=5):
    Z = PCA(n_components=min(n_pca, spectra.shape[1])).fit_transform(spectra)
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
