"""Honest floor for challenge 3.12: screenshots only, no DOM, no API, no LLM.
parse_gui: OpenCV edge/contour boxes labelled "button" with empty labels. All action tasks are no-ops."""
import cv2
import numpy as np


def parse_gui(screen, info):
    img = screen.screenshot()
    gray = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out, seen = [], set()
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 14 <= w <= 260 and 12 <= h <= 44 and w >= h and (x // 4, y // 4, w // 4, h // 4) not in seen:
            seen.add((x // 4, y // 4, w // 4, h // 4))
            out.append({"bbox": [int(x), int(y), int(x + w), int(y + h)], "type": "button", "label": ""})
    return out


def open_gun_valve(screen, info): pass
def acquire_image(screen, info): pass
def find_feature(screen, info): pass
def change_magnification(screen, info, factor): pass
def change_beam_diameter(screen, info, factor): pass
def maximize_focus(screen, info): pass
def store_image(screen, info, folder): return ""
def run_api_sequence(screen, info, calls): pass
