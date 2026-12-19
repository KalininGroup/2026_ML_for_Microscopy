"""The scale bar drawn on the zoomable pictures. Looks only; nothing is measured here."""

# Length shown = the largest of the steps that fits in 22% of the picture at the present zoom:
#     bar length on screen = nm / px_nm * scale.
JS = """
function scaleBar(ctx, scale, width, height, px) {
  if (!px) return;
  let nm = 50;
  [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].forEach(s => {
    if (s / px * scale <= width * 0.22) nm = s;
  });
  const len = nm / px * scale, x = width - len - 22, y = height - 18;
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(255,255,255,0.92)'; ctx.fillRect(x - 10, y - 26, len + 20, 36);
  ctx.fillStyle = '#000'; ctx.fillRect(x, y - 2, len, 5);
  ctx.font = 'bold 13px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  ctx.fillText(nm >= 1000 ? nm / 1000 + ' \\u00b5m' : nm + ' nm', x + len / 2, y - 8);
}
"""
