"""Rebuild the small green-channel calibration bank from verified local pixels."""
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parent
DIGEST = 'de5007af36b0e35b5b860b4895d7b48fa5ca66474a5682dbfa64e452d9a0ac67'


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        manifest = (self.path / 'evidence.sha256').read_bytes()
        if hashlib.sha256(manifest).hexdigest() != DIGEST:
            raise ValueError('unknown recording manifest')
        self.digests = dict(line.split('  ', 1)[::-1] for line in manifest.decode().splitlines())

    def read(self, name):
        expected = self.digests[name]
        data = (self.path / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('recording mismatch: ' + name)
        return data


def build(archive):
    from io import BytesIO
    bank = json.loads(archive.read('problem/templates.json'))

    def tile(name, box):
        with Image.open(BytesIO(archive.read(name + '.png'))) as im:
            return im.getchannel('G').crop(box).tobytes().hex()

    # Each source and seconds reading was transcribed from the calibration PNGs.
    digits = {}
    seconds = dict(zero=17, opening=3, bad=26, held=48, probe4=65, restored=90,
                   before=11, fresh8=9, correct=30, confirmed=36, probe3=44)
    readings = [('calibration/'+name,n) for name,n in seconds.items()]
    # Subpixel rasterization differs by column. Fill missing digit variants
    # from the visible clock of the demonstration, never from test labels.
    readings += [('e04/001',5),('e04/006',12),('e04/007',13),('e04/012',19)]
    for stem, second in readings:
        for i, digit in enumerate(str(second)):
            x = 70 + 8*i
            glyph = tile(stem, (x,103,x+8,116))
            assert digits.setdefault(glyph,int(digit))==int(digit)
    bank['digits'] = digits
    for name, box in {
        'session':(23,56,165,73), 'camera':(760,72,980,92),
        'instrument':(496,133,790,155), 'defocus':(496,440,548,451),
        'intensity':(779,413,852,423), 'time':(23,103,67,116),
        'down':(471,110,481,118),
    }.items():
        bank[name] = tile('calibration/zero', box)
    bank['inactive'] = tile('calibration/restored',(760,72,980,92))
    bank['right'] = tile('calibration/fresh8',(471,110,481,118))
    bank['base'] = tile('e04/000',(552,600,696,635))
    # A setup landmark for the exposed camera monitor, outside the F12 report.
    bank['exposed'] = tile('e04/001',(976,445,1068,475))
    bank['seconds_units'] = sorted({tile(stem,(78+8*len(str(sec)),103,86+8*len(str(sec)),116)) for stem,sec in readings})
    return bank


if __name__ == '__main__':
    print(json.dumps(build(Archive(sys.argv[1])), sort_keys=True))
