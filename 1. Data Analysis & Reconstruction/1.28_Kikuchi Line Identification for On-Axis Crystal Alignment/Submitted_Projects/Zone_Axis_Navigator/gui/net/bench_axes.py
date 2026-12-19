"""Accuracy of the browser's all-zone-axes engine on the notebook's 56 test patterns.

    python gui/net/bench_axes.py TEST_PATTERNS.npz

Makes the same 56 FluCam-like test images as section 9 of Kikuchi_GaAs_all_zone_axes.ipynb (same random numbers),
then reads them with gui/orient.js in Node.js and compares with the known orientations. Needs numpy, scipy and Node.
"""
import json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main(test_path):
    sys.path.insert(0, HERE)
    import axes_ref as A
    tests = A.test_set(np.load(test_path))
    with tempfile.TemporaryDirectory() as d:
        meta = []
        for i, t in enumerate(tests):
            t['image'].astype('<f4').tofile(os.path.join(d, f't{i}.f32'))
            meta.append(dict(material=t['material'], zone=t['zone'], size=t['image'].shape[0], center=t['center'].tolist(), G=t['G'].tolist()))
        with open(os.path.join(d, 'tests.json'), 'w') as f: json.dump(meta, f)
        return subprocess.call(['node', os.path.join(HERE, 'bench_axes.js'), d])


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
