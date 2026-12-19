"""FluCam frames of the dataset: TIA .emi files that hold one 512 x 512 int32 image. Tilts (alpha, beta) are in the file names."""
import glob, os, re
import numpy as np

SIZE, OFFSET = 512, 992  # byte offset of the image: the only one where the values are small counts (0 to a few thousand)


def read(f):
    return np.frombuffer(open(f, "rb").read(), np.uint8)[OFFSET:OFFSET + SIZE * SIZE * 4].view("<i4").reshape(SIZE, SIZE)


def frames(folder):
    """All patterns, without the one file that is an exact copy of another (20.54.57, saved twice)."""
    out = []
    for f in sorted(glob.glob(folder + "/*.emi")):
        m = re.search(r"FluCam\s*([+-]\d+)\s+([+-]\d+)", f)
        img = read(f).astype(np.float32)
        if not any((img == o["img"]).all() for o in out): out.append(dict(name=os.path.basename(f), tilt=tuple(int(v) / 100 for v in m.groups()) if m else None, img=img))
    return out
