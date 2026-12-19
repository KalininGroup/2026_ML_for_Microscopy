"""REVEAL-EM offline image features; no microscope connection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def centroid(image, px):
    a = np.asarray(image, dtype=float)
    total = a.sum()
    if a.ndim != 2 or not np.isfinite(total) or total <= 0 or np.any(a < 0):
        raise ValueError('Invalid intensity image')
    h, w = a.shape
    x = np.arange(w) - (w - 1) / 2
    y = (h - 1) / 2 - np.arange(h)
    return np.array([a.sum(axis=0) @ x, a.sum(axis=1) @ y]) * px / total


def grating(image, px):
    a = np.asarray(image, dtype=float)
    if a.shape != (256, 256) or not np.isfinite(a).all() or np.ptp(a) == 0:
        raise ValueError('Invalid grating crop')
    pad = 8
    n = a.shape[0] * pad
    a = (a - a.mean()) * np.outer(np.hanning(256), np.hanning(256))
    p = np.abs(np.fft.fftshift(np.fft.fft2(a, s=(n, n)))) ** 2
    c = n // 2
    p[c-3*pad:c+3*pad+1, c-3*pad:c+3*pad+1] = 0
    j, i = np.unravel_index(p.argmax(), p.shape)
    if not (0 < j < n-1 and 0 < i < n-1) or p[j, i] <= 0:
        raise ValueError('Invalid FFT peak')
    def offset(l, m, r):
        d = l - 2*m + r
        return float(np.clip(0.5*(l-r)/d, -.5, .5)) if d < 0 else 0.0
    kx = (i + offset(p[j,i-1], p[j,i], p[j,i+1]) - c)/(n*px)
    ky = -(j + offset(p[j-1,i], p[j,i], p[j+1,i]) - c)/(n*px)
    period = 1/np.hypot(kx, ky)
    return {'period_mm': float(period*1000), 'magnification': float(period/463e-9),
            'rotation_mod90_deg': float(np.degrees(np.arctan2(ky,kx)) % 90),
            'peak_to_median_power': float(p[j,i]/max(float(np.median(p)), np.finfo(float).tiny))}


def self_test():
    y, x = np.indices((256, 256), dtype=float)
    y = -y
    t = np.deg2rad(28)
    a = 4 + np.cos(2*np.pi*(x*np.cos(t)+y*np.sin(t))/24) + np.cos(2*np.pi*(-x*np.sin(t)+y*np.cos(t))/24)
    g = grating(a, 28e-6)
    assert abs(g['period_mm'] - .672) < .00672
    assert abs((g['rotation_mod90_deg']-28+45)%90-45) < 1
    b = np.exp(-((x-125)**2+(y+125)**2)/200)
    d = np.roll(b, (-7, 5), axis=(0,1))
    assert np.allclose((centroid(d, 28e-6)-centroid(b, 28e-6))*1000, [.14,.196], atol=1e-8)
    print('SYNTHETIC PERIOD, ANGLE AND CENTROID TESTS: PASS')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', nargs='?', type=Path)
    args = p.parse_args()
    self_test()
    if args.run is None:
        return
    run = args.run
    record = json.loads((run/'diagnostic.json').read_text(encoding='utf-8'))
    assert len(record['shots']) == 2
    assert record['state_after']['acquisitions'] - record['state_before']['acquisitions'] == 2
    rows = []
    for s in record['shots']:
        path = run/(s['name']+'.npy')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == s['sha256'], 'Hash mismatch'
        a = np.load(path, allow_pickle=False)
        assert a.shape == (2048,2048) and a.dtype == np.uint32
        px = float(s['metadata']['pixel_size_m'])
        assert np.isclose(px, 28e-6, rtol=1e-6, atol=0)
        crop = a[896:1152,896:1152]
        rows.append({'name':s['name'], **grating(crop,px),
                     'crop_centroid_mm': (centroid(crop,px)*1000).tolist(),
                     'full_centroid_mm': (centroid(a,px)*1000).tolist(),
                     'crop_fraction': float(crop.sum()/a.sum())})
    assert [r['name'] for r in rows] == ['baseline','deflector_x05']
    shifts = {k.replace('centroid','shift'): (np.array(rows[1][k])-rows[0][k]).tolist()
              for k in ['crop_centroid_mm','full_centroid_mm']}
    result = {'source':str(run), 'shots':rows, 'displacement':shifts,
              'new_acquisitions':0, 'limitations':'Two frames only; no repeatability, calibrated uncertainty or parameter recovery established.'}
    dest = run/'g2_features.json'
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('SAVED:',dest)


if __name__ == '__main__':
    main()
