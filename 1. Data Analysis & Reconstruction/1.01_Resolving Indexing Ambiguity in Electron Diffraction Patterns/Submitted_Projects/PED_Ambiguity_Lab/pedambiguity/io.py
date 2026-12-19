"""Input adapters; no resampling of diffraction images."""
from pathlib import Path
import io, zipfile
import numpy as np
from PIL import Image, ImageSequence

MAX_MEMBER = 256 * 1024 * 1024
MAX_ARCHIVE = 12 * 1024**3

def _tiff(source, label):
    with Image.open(source) as im:
        if im.format != "TIFF":
            raise ValueError(f"{label}: expected TIFF")
        for j, frame in enumerate(ImageSequence.Iterator(im)):
            if frame.width*frame.height > 16_777_216:
                raise ValueError("Image exceeds the prototype pixel limit")
            a = np.asarray(frame)
            if a.ndim != 2:
                raise ValueError(f"{label}: only single-channel diffraction TIFFs are supported")
            yield f"{label}#{j+1}", a.astype(np.float64)

def patterns(paths):
    """Yield (source/frame label, 2-D float intensity) in deterministic input order."""
    for p in map(Path, paths):
        ext=p.suffix.lower()
        if ext in (".tif",".tiff"):
            yield from _tiff(p,p.name)
        elif ext == ".zip":
            with zipfile.ZipFile(p) as z:
                entries=sorted((x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in (".tif",".tiff")),key=lambda x:x.filename)
                if not entries: raise ValueError(f"{p.name}: no TIFF members")
                if sum(x.file_size for x in entries)>MAX_ARCHIVE: raise ValueError("ZIP uncompressed TIFF size exceeds limit")
                if len({x.filename for x in entries})!=len(entries): raise ValueError("ZIP contains duplicate TIFF names")
                for entry in entries:
                    if entry.file_size>MAX_MEMBER: raise ValueError("TIFF member exceeds limit")
                    # Read in memory; never extract archive paths onto disk.
                    yield from _tiff(io.BytesIO(z.read(entry)), f"{p.name}:{entry.filename}")
        elif ext == ".blo":
            try:
                from rsciio.blockfile import file_reader
            except ImportError as exc:
                raise RuntimeError("Install BLO support: python -m pip install rosettasciio") from exc
            blocks=file_reader(str(p),lazy=False)
            n=0
            for block_no, block in enumerate(blocks):
                a=np.asarray(block["data"])
                if a.ndim<2: raise ValueError("Unsupported BLO array dimensions")
                if a.shape[-1]*a.shape[-2]>16_777_216: raise ValueError("BLO detector exceeds pixel limit")
                for idx in np.ndindex(a.shape[:-2]):
                    n+=1
                    yield f"{p.name}:block{block_no+1}:{idx}", np.asarray(a[idx],dtype=float)
            if n==0: raise ValueError("BLO has no diffraction frames")
        else:
            raise ValueError(f"Unsupported file: {p.name}")
