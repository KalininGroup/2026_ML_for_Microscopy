"""Two views of one image side by side that zoom and move together.

Left: the doctor's marking. Right: what the app measured along it.
"""
import streamlit as st

HTML = """
<div class="cmp">
  <div class="bar"><button>Fit view</button>
    <span>Wheel: zoom, drag: move. Both pictures move together.</span></div>
  <div class="pair">
    <figure><figcaption>The doctor's marking (green)</figcaption><canvas></canvas></figure>
    <figure><figcaption>The app: yellow = line, blue = dark lines found, orange = rejected, magenta = long unmeasured stretch</figcaption><canvas></canvas></figure>
  </div>
</div>
"""

CSS = """
.cmp { font: 14px sans-serif; color: var(--st-text-color); }
.bar { display: flex; gap: 8px; align-items: center; margin-bottom: 6px; }
.bar button { padding: 4px 10px; border: 1px solid #999; border-radius: 6px;
  background: transparent; color: inherit; cursor: pointer; }
.pair { display: flex; gap: 8px; }
figure { flex: 1; margin: 0; min-width: 0; }
figcaption { min-height: 36px; }
canvas { width: 100%; height: 520px; background: #222; cursor: grab; touch-action: none; }
"""

JS = """
const store = new WeakMap();

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.cmp');
  const views = [...root.querySelectorAll('canvas')];
  let S = store.get(views[0]);
  if (!S) {
    S = { scale: 1, tx: 0, ty: 0, touched: false, src: [null, null], img: [null, null], down: null };
    store.set(views[0], S);
    S.fit = () => {
      const img = S.img[0] || S.img[1], cv = views[0];
      if (!img || !cv.clientWidth) return;
      S.scale = Math.min(cv.clientWidth / img.width, cv.clientHeight / img.height);
      S.tx = (cv.clientWidth - img.width * S.scale) / 2;
      S.ty = (cv.clientHeight - img.height * S.scale) / 2;
    };
    S.draw = () => views.forEach((cv, i) => {
      const ctx = cv.getContext('2d'), k = window.devicePixelRatio || 1;
      cv.width = cv.clientWidth * k; cv.height = cv.clientHeight * k;
      ctx.setTransform(k, 0, 0, k, 0, 0);
      if (!S.img[i]) return;
      ctx.imageSmoothingEnabled = S.scale < 1;
      ctx.drawImage(S.img[i], S.tx, S.ty, S.img[i].width * S.scale, S.img[i].height * S.scale);
      if (i === 0) return;
      const X = x => S.tx + (x + 0.5) * S.scale, Y = y => S.ty + (y + 0.5) * S.scale;
      const path = (pts, colour, width) => {
        ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
        pts.forEach((p, j) => j ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
        ctx.stroke();
      };
      const o = S.data.overlay;
      o.ticks.forEach(t => path([[t[0], t[1]], [t[2], t[3]]],
        t[4] === 2 ? '#ff2fd0' : t[4] ? 'rgba(42,120,214,.45)' : 'rgba(235,104,52,.95)',
          t[4] === 2 ? 3 : 1));
      ctx.fillStyle = '#7ec3ff';
      o.dots.forEach(p => { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 1.8, 0, 7); ctx.fill(); });
      S.data.lines.forEach(l => path(l, '#ffd400', 1.2));
      const h = o.highlight;
      path([[h[0], h[1]], [h[2], h[3]]], '#ffe000', 3);
    });
    const at = (cv, e) => { const b = cv.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    views.forEach(cv => {
      cv.addEventListener('pointerdown', e => {
        cv.setPointerCapture(e.pointerId); S.down = { p: at(cv, e), tx: S.tx, ty: S.ty };
      });
      cv.addEventListener('pointermove', e => {
        if (!S.down) return;
        const p = at(cv, e);
        S.tx = S.down.tx + p[0] - S.down.p[0]; S.ty = S.down.ty + p[1] - S.down.p[1];
        S.touched = true; S.draw();
      });
      cv.addEventListener('pointerup', () => { S.down = null; });
      cv.addEventListener('wheel', e => {
        e.preventDefault();
        const p = at(cv, e), next = Math.min(40, Math.max(0.1, S.scale * Math.exp(-e.deltaY * 0.0015)));
        S.tx = p[0] - (p[0] - S.tx) * next / S.scale;
        S.ty = p[1] - (p[1] - S.ty) * next / S.scale;
        S.scale = next; S.touched = true; S.draw();
      }, { passive: false });
    });
    root.querySelector('button').addEventListener('click', () => { S.touched = false; S.fit(); S.draw(); });
    new ResizeObserver(() => { if (!S.touched) S.fit(); S.draw(); }).observe(views[0]);
  }
  S.data = data;
  [data.left, data.right].forEach((src, i) => {
    if (S.src[i] === src) return;
    S.src[i] = src;
    const img = new Image();
    img.onload = () => { S.img[i] = img; if (!S.touched) S.fit(); S.draw(); };
    img.src = src;
  });
  S.draw();
}
"""

_view = st.components.v2.component("lamina_compare", html=HTML, css=CSS, js=JS)


def compare_canvas(marked_url, image_url, overlay, lines, key):
    _view(key=key, data=dict(left=marked_url, right=image_url, overlay=overlay, lines=lines))
