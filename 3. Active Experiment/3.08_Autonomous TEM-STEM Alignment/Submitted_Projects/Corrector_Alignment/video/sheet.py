"""Contact sheets of stills, 4 per image: python sheet.py VID [first last]"""
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
vid = sys.argv[1]
st = HERE / "work" / vid / "stills"
files = sorted(st.glob("s*_end.png"))
if len(sys.argv) > 3:
    a, b = int(sys.argv[2]), int(sys.argv[3])
    files = [f for f in files if a <= int(f.name[1:4]) <= b]
out = HERE / "work" / vid / "sheets"
out.mkdir(exist_ok=True)
for k in range(0, len(files), 4):
    sheet = Image.new("RGB", (1920, 1080), "white")
    for j, f in enumerate(files[k:k + 4]):
        im = Image.open(f).convert("RGB").resize((960, 540), Image.LANCZOS)
        sheet.paste(im, ((j % 2) * 960, (j // 2) * 540))
    p = out / ("sheet_%02d.png" % (k // 4))
    sheet.save(p)
    print(p.name, [f.name for f in files[k:k + 4]])
