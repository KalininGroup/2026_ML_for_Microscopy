import cv2
import numpy as np


def overlay(gray, masks, events, contours=True):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if contours:
        for mask, color in zip(masks, [(99, 231, 210), (183, 162, 255)]):
            paths, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, paths, -1, color, 2, cv2.LINE_AA)
    for e in events:
        if not e["accepted"]:
            continue
        draw_gap(rgb, e)
    return rgb


def draw_gap(rgb, event, x0=0, y0=0):
    color = (255, 202, 48) if event["membrane"] == "IM" else (255, 90, 94)
    for x, y in zip(event["arc_xs"], event["arc_ys"]):
        cv2.circle(rgb, (round(float(x))-x0, round(float(y))-y0), 5, color, -1, cv2.LINE_AA)



def gap_detail(gray, boundaries, event):
    """Show the same field twice, highlighting only this gap on the right."""
    x = np.asarray(event["arc_xs"])
    y = np.asarray(event["arc_ys"])
    size = min(min(gray.shape), max(88, int(np.ceil(max(np.ptp(x), np.ptp(y)))) + 28))
    x0, y0 = (int(np.clip((a.min()+a.max()-size)/2, 0, dim-size))
              for a, dim in zip((x, y), gray.shape[::-1]))
    region = np.s_[y0:y0+size, x0:x0+size]
    marked = boundaries[region].copy()
    draw_gap(marked, event, x0, y0)
    return np.hstack((cv2.cvtColor(gray[region], cv2.COLOR_GRAY2RGB), marked))


def legend_items():
    items = [("Inner membrane", (99, 231, 210), "line"),
             ("Outer membrane", (183, 162, 255), "line"),
             ("IM detected gap", (255, 202, 48), "dot"),
             ("OM detected gap", (255, 90, 94), "dot")]
    return items


def legend_html(items):
    labels = []
    for label, color, shape in items:
        style = {"line": "width:20px;height:4px;", "dot": "width:12px;height:12px;"}[shape]
        labels.append(f'<span style="display:flex;align-items:center;gap:7px">'
                      f'<i style="border-radius:8px;background:rgb{color};{style}"></i>{label}</span>')
    return ('<div style="background:#172d40;color:white;padding:10px 14px;border-radius:10px;'
            'display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px">' + ''.join(labels) + '</div>')


def with_legend(rgb, items):
    """Append the key below the image, preserving pixel coordinates."""
    bar = np.full((92, rgb.shape[1], 3), (23, 45, 64), dtype=np.uint8)
    for i, (label, color, shape) in enumerate(items):
        x, y = 28 + (i % 3) * 338, 25 + (i // 3) * 42
        if shape == "line":
            cv2.line(bar, (x-12, y), (x+12, y), color, 4, cv2.LINE_AA)
        else:
            cv2.circle(bar, (x, y), 9, color, -1, cv2.LINE_AA)
        cv2.putText(bar, label, (x+23, y+7), cv2.FONT_HERSHEY_SIMPLEX, .7,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((rgb, bar))
