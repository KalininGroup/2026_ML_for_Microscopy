"""Puts saved steps (GUI_AGENT_TRACE folders) together into a short video with title cards.
Usage: video.py <storyboard.json> <out.mp4>.  The storyboard is a list of
  {"card": ["big line", "small line", ...], "seconds": 4}
  {"steps": "folder", "task": "maximize_focus", "from": 1, "to": 99, "each": 0.5, "title": "text at the top"}"""
import json, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS, W, H = 10, 1600, 1000
font = lambda n, bold=True: ImageFont.truetype("C:/Windows/Fonts/segoeui%s.ttf" % ("b" if bold else ""), n)


def card(lines):
    im = Image.new("RGB", (W, H), (18, 24, 32))
    d, y = ImageDraw.Draw(im), 500 - 45 * len(lines)
    for i, t in enumerate(lines):
        d.text((W / 2, y), t, font=font(64 if i == 0 else 38, i == 0), fill=(255, 255, 255) if i == 0 else (190, 205, 220), anchor="ma")
        y += 120 if i == 0 else 64
    return np.asarray(im)


def step(path, title):
    im = Image.open(path).convert("RGB")
    if title:
        d = ImageDraw.Draw(im)
        w = d.textlength(title, font=font(34))
        d.rectangle((W / 2 - w / 2 - 24, 60, W / 2 + w / 2 + 24, 118), fill=(18, 24, 32))
        d.text((W / 2, 66), title, font=font(34), fill=(255, 255, 255), anchor="ma")
    return np.asarray(im)


def main(board, out):
    v, total = cv2.VideoWriter(out, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, (W, H)), 0
    if not v.isOpened():
        v = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def add(im, seconds):
        nonlocal total
        n = max(1, round(seconds * FPS))
        total += n
        for _ in range(n):
            v.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))

    for b in json.loads(Path(board).read_text(encoding="utf8")):
        if "card" in b:
            add(card(b["card"]), b.get("seconds", 4))
            print("%6.1f s  card  %s" % (total / FPS, b["card"][0]))
            continue
        files = sorted(Path(b["steps"]).glob("*_%s.png" % b["task"]))
        files = [f for f in files if b.get("from", 1) <= int(f.name[:3]) <= b.get("to", 999)]
        for i, f in enumerate(files):
            add(step(f, b.get("title")), b.get("last", 1.5) if i == len(files) - 1 else b.get("each", 0.5))
        print("%6.1f s  %d steps of %s" % (total / FPS, len(files), b["task"]))
    v.release()


main(*sys.argv[1:])
