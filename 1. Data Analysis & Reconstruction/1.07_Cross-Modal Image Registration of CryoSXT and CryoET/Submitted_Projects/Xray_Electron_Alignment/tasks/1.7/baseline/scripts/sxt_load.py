import sys, glob, numpy as np, tifffile, mrcfile
R = sys.argv[1]
for p in sorted(glob.glob(R + "/**/*.tif", recursive=True)):
    with tifffile.TiffFile(p) as t:
        pg = t.pages[0]; a = pg.asarray()
        res = pg.tags.get("XResolution"); unit = pg.tags.get("ResolutionUnit")
        print(p.replace(R, ""), "| pages", len(t.pages), "| shape", a.shape, a.dtype, "| min/max", a.min(), a.max(),
              "| XRes", res.value if res else None, unit.value if unit else None, "| desc", (pg.description or "")[:200].replace("\n", " "))
for p in sorted(glob.glob(R + "/**/*.mrc", recursive=True)):
    with mrcfile.open(p, permissive=True) as m:
        print(p.replace(R, ""), "| shape(z,y,x)", m.data.shape, m.data.dtype, "| voxel A", m.voxel_size, "| min/max/mean", float(m.data.min()), float(m.data.max()), float(m.data.mean()))
