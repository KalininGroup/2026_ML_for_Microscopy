"""Repinta en ingles el titulo y los pies de las capturas. Uso: pie_en.py origen destino titulo pie1 pie2"""
import sys
from PIL import Image, ImageDraw, ImageFont
src, out, title, *caps = sys.argv[1:]
f = lambda n, b=True: ImageFont.truetype("C:/Windows/Fonts/segoeui%s.ttf" % ("b" if b else ""), n)
im = Image.open(src).convert("RGB"); d = ImageDraw.Draw(im)
d.rectangle((0, 0, im.width, 83), fill="white"); d.rectangle((0, im.height - 86, im.width, im.height), fill="white")
d.text((24, 18), title, font=f(40), fill=(20, 24, 32))
for i, c in enumerate(caps): d.text((24 + i * 1024, im.height - 72), c, font=f(30, False), fill=(60, 66, 78))
im.save(out)
