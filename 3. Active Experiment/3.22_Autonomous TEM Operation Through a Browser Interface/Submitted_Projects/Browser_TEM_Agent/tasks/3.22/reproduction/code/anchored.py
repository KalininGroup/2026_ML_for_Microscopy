"""Find visible screen labels before sampling their neighbouring controls."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from reader import report

REFERENCE = Path(__file__).resolve().parents[1] / 'templates'
def template(file, box):
    with Image.open(REFERENCE/file) as im:
        return np.asarray(im.convert('L').crop(box))

GOAL = template('03-reset-goals.png', (70,516,180,530))
ROWS = {
    'FOCUS': template('05-reset-focus.png',(16,250,77,270)),
    'INTENSITY': template('02-intensity-row.png',(16,206,93,226)),
}

def locate(im, glyphs, area=None):
    if area is None:
        area = (0,0,*im.size)
    region = np.asarray(im.crop(area).convert('L'))
    result = cv2.matchTemplate(region,glyphs,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y) = cv2.minMaxLoc(result)
    if score >= .94:
        return (int(x+area[0]),int(y+area[1]))
    return None

def read_goals(im):
    anchor = locate(im, GOAL)
    if anchor is None:
        return dict(text='', goals=None, focus_goal=None, alpha_max=None, anchor=None)
    x,y=anchor
    return dict(**report(im,(x-51,y-29,x+300,y+50)),anchor=anchor)

def row_y(im,name):
    anchor=locate(im,ROWS[name],(10,98,321,470))
    return None if anchor is None else anchor[1]+10
