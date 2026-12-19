"""Reading Nanosurf WaveMode NMA .nhf files (HDF5) and small helpers. Data folder: FORCE_DATA, results: FORCE_OUT (defaults inside the repository)."""
import glob, os, h5py, numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
ROOT = os.environ.get('FORCE_DATA', REPO + '/data/1.13-15')
OUT = os.environ.get('FORCE_OUT', REPO + '/outputs/1.13-15')
NPTS = 612            # points per pixel curve = one drive period
FREQ = 4900.0         # Hz, WaveMode drive frequency  -> 3.0 MS/s


def files():
    return sorted(glob.glob(ROOT + '/**/*.nhf', recursive=True))


def short(f):
    b = os.path.basename(f).replace('fast_WNMA_self_adjust_air_PS-LDPE_', '').replace('.nhf', '')
    return b.replace('95.41176470588235', '95.4').replace('96.47058823529412', '96.5')


class Map:
    """One map: free wave (nm), lazy per-pixel curves (counts), metadata. seg = 0 forward scan, 1 backward scan."""
    def __init__(self, path, seg=0):
        self.path = path
        self.h = h5py.File(path, 'r')
        g = self.h['group_0000']
        a = {k: str(v) for k, v in g.attrs.items()}
        self.attrs = a
        self.sens = float(a['spm_probe_calibration_deflection_sensitivity'])   # m/V
        self.k = float(a['spm_probe_calibration_spring_constant'])             # N/m
        self.size_um = float(a['rect_axis_range'].strip('[]').split()[0]) * 1e6
        self.nm_per_count = 5.0 / 32767 * self.sens * 1e9
        self.fw = g['dataset_0000'][:].astype(np.float64)                      # free wave, counts
        s = g['subgroup_%04d' % seg]
        self.curves = s['dataset_0018']                                        # (512*512*612,) int16
        self.baseline = s['dataset_0020'][:].astype(np.float64)                # NMA deflection baseline, counts
        self.npix = 512

    def rows(self, r0, r1):
        """curves of image rows r0..r1 -> (r1-r0, 512, 612) int16"""
        n = self.npix
        return self.curves[r0 * n * NPTS:r1 * n * NPTS].reshape(r1 - r0, n, NPTS)
