"""Parejas 'antes / despues' con titulo, para explicar el agente. Uso: capturas.py salida.png "titulo" img1 "pie1" img2 "pie2" [...]"""
import sys
from PIL import Image, ImageDraw, ImageFont
out, title, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
W = 1000
f = lambda n, b=True: ImageFont.truetype("C:/Windows/Fonts/segoeui%s.ttf" % ("b" if b else ""), n)
ims = []
for p, cap in zip(rest[::2], rest[1::2]):
    im = Image.open(p).convert("RGB")
    ImageDraw.Draw(im).rectangle((0, im.height - 48, im.width, im.height), fill=(16, 18, 22))      # quitar el rotulo tecnico
    ims.append((im.crop((0, 0, im.width, im.height - 48)).resize((W, round(W * (im.height - 48) / im.width)), Image.LANCZOS), cap))
h = ims[0][0].height
cv = Image.new("RGB", (len(ims) * W + (len(ims) + 1) * 24, h + 170), "white")
d = ImageDraw.Draw(cv)
d.text((24, 18), title, font=f(40), fill=(20, 24, 32))
for i, (im, cap) in enumerate(ims):
    x = 24 + i * (W + 24)
    cv.paste(im, (x, 84))
    d.text((x, 84 + h + 14), cap, font=f(30, False), fill=(60, 66, 78))
cv.save(out)
