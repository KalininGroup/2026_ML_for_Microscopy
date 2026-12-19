"""Read-only zoomable picture for the comparison screen: the image, an optional layer of filter
pixels and any number of coloured polylines. All line coordinates are native image pixels."""
import streamlit as st

import scale_bar

HTML = """
<div class="mc">
  <div class="bar"><button>Fit view</button><span>Zoom: pinch, or Ctrl/Cmd + wheel. Move: drag.</span></div>
  <canvas></canvas>
</div>
"""

CSS = """
.mc { font: 14px sans-serif; color: var(--st-text-color); }
.bar { display: flex; gap: 10px; align-items: center; margin-bottom: 6px; }
.bar button { padding: 4px 10px; border: 1px solid #999; border-radius: 6px;
  background: transparent; color: inherit; cursor: pointer; }
canvas { width: 100%; height: 700px; background: #222; cursor: grab; touch-action: none; }
"""

JS = """
const store = new WeakMap();

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.mc');
  const cv = root.querySelector('canvas'), ctx = cv.getContext('2d');
  let S = store.get(cv);
  if (!S) {
    S = { scale: 1, tx: 0, ty: 0, src: null, img: null, layers: new Map(), down: null };
    store.set(cv, S);
    S.fit = () => {
      if (!S.img) return;
      S.scale = Math.min(cv.clientWidth / S.img.width, cv.clientHeight / S.img.height);
      S.tx = (cv.clientWidth - S.img.width * S.scale) / 2;
      S.ty = (cv.clientHeight - S.img.height * S.scale) / 2;
    };
    S.draw = () => {
      const k = window.devicePixelRatio || 1;
      cv.width = cv.clientWidth * k; cv.height = cv.clientHeight * k;
      ctx.setTransform(k, 0, 0, k, 0, 0);
      ctx.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
      if (!S.img) return;
      if (!S.touched) S.fit();       // the size may have been zero while the tab was hidden
      const w = S.img.width * S.scale, h = S.img.height * S.scale;
      ctx.imageSmoothingEnabled = S.scale < 1;
      ctx.drawImage(S.img, S.tx, S.ty, w, h);
      S.data.layers.forEach(src => {
        const l = S.layers.get(src);
        if (l && l.complete) ctx.drawImage(l, S.tx, S.ty, w, h);
      });
      const X = x => S.tx + (x + 0.5) * S.scale, Y = y => S.ty + (y + 0.5) * S.scale;
      const stroke = (lines, colour, width, dash) => {
        ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.setLineDash(dash);
        ctx.lineCap = dash.length ? 'butt' : 'round';
        lines.forEach(l => {
          ctx.beginPath();
          l.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
          ctx.stroke();
        });
      };
      S.data.groups.forEach(g => {
        if (g.casing) stroke(g.lines, g.casing, g.width + 3, g.dash || []);   // dark edge
        stroke(g.lines, g.colour, g.width, g.dash || []);
      });
      ctx.setLineDash([]);
      scaleBar(ctx, S.scale, cv.clientWidth, cv.clientHeight, S.data.px);
    };
    const at = e => { const b = cv.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    cv.addEventListener('pointerdown', e => {
      cv.setPointerCapture(e.pointerId); S.down = { p: at(e), tx: S.tx, ty: S.ty };
    });
    cv.addEventListener('pointermove', e => {
      if (!S.down) return;
      const p = at(e);
      S.touched = true; S.tx = S.down.tx + p[0] - S.down.p[0]; S.ty = S.down.ty + p[1] - S.down.p[1];
      S.draw();
    });
    cv.addEventListener('pointerup', () => { S.down = null; });
    cv.addEventListener('wheel', e => {
      if (!e.ctrlKey && !e.metaKey) return;        // a plain wheel scrolls the page
      e.preventDefault();
      const p = at(e), next = Math.min(40, Math.max(0.1, S.scale * Math.exp(-e.deltaY * 0.0015)));
      S.tx = p[0] - (p[0] - S.tx) * next / S.scale;
      S.ty = p[1] - (p[1] - S.ty) * next / S.scale;
      S.scale = next; S.touched = true; S.draw();
    }, { passive: false });
    root.querySelector('button').addEventListener('click', () => { S.touched = false; S.fit(); S.draw(); });
    new ResizeObserver(() => { if (!S.touched) S.fit(); S.draw(); }).observe(cv);
  }
  S.data = data;
  if (S.src !== data.image) {
    S.src = data.image;
    const img = new Image();
    img.onload = () => { S.img = img; S.touched = false; S.fit(); S.draw(); };
    img.src = data.image;
  }
  data.layers.forEach(src => {
    if (S.layers.has(src)) return;
    const layer = new Image();
    layer.onload = () => S.draw();
    layer.src = src;
    S.layers.set(src, layer);
  });
  S.draw();
}
"""

_canvas = st.components.v2.component("lamina_methods", html=HTML, css=CSS, js=scale_bar.JS + JS)


def methods_canvas(image_url, layer_urls, groups, key):
    """layer_urls: transparent PNGs, drawn in order under the lines. groups: list of
    dict(colour, width, lines) and optionally dash (list) and casing (colour)."""
    _canvas(key=key, data=dict(image=image_url, layers=layer_urls, groups=groups,
                               px=st.session_state.get("lc-px")))
