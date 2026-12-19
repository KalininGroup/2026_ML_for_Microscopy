import sys
from PIL import Image
d = sys.argv[1]
# figure: alarm against baseline
a = Image.open("results/track_a/official_figure_slide.png").convert("RGB")
W, H = a.size; s = H / 1080.0
bg = a.getpixel((5, 5)); print("alarm", a.size, "bg", bg)
def box(im, y0, y1, x0=0, x1=None):
    x1 = im.width if x1 is None else x1
    im.paste(bg, (int(x0), int(y0 * s), int(x1), int(y1 * s)))
box(a, 222, 290)            # subtitle "50 official validation scans ..."
box(a, 416, 452)            # grey sub-labels under the three headings
top = a.crop((0, int(40 * s), W, int(215 * s)))
mid = a.crop((0, int(360 * s), W, int(870 * s)))
out = Image.new("RGB", (W, top.height + mid.height + int(20 * s)), bg)
out.paste(top, (0, 0)); out.paste(mid, (0, top.height + int(20 * s)))
out.save(d + "/official_figure_slide.png"); print("->", out.size)
# figure: quality page
q = Image.open("results/track_q/report_page_example.png").convert("RGB")
W, H = q.size; s = H / 1215.0
print("page", q.size, "bg", q.getpixel((5, 5)))
q2 = q.crop((int(40 * s), int(118 * s), W - int(40 * s), int(1112 * s)))
q2.save(d + "/report_page_example.png"); print("->", q2.size)
