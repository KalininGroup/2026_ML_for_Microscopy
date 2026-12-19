"""Reproduce the two folder arrival tests using the supplied images."""
from pathlib import Path
from unittest.mock import patch
from semlive import rate
from pipeline import cpu
import cv2 as cv
base=Path(__file__).resolve().parent
def source():
    for path in sorted((base/'data'/'inconel').glob('*.tif')):
        yield path.name,cv.imread(str(path),0)

if __name__=='__main__':
    cpu(4)
    out=base/'review'/'fast_s1'
    with patch.object(rate,'frames',source):
        rate.bench(.25,7,False,out/'full')
    rate.bench(1,12,False,out/'roi')
