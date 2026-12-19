"""Slider with the whole image under it. The yellow box follows the slider while it is dragged;
Python is told the chosen place only when the slider is released (the graphs are redrawn then).
Display only: nothing is measured here."""
import streamlit as st

import scale_bar

HTML = """
<div class="pp">
  <div class="title">Choose a place along the line (the yellow box shows where it is)</div>
  <div class="row"><button data-d="-1" title="Previous place">&#9664;</button>
    <input type="range" step="1">
    <button data-d="1" title="Next place">&#9654;</button></div>
  <div class="info"></div>
  <canvas></canvas>
  <div class="note">Blue: measured line. L and R: left and right end of the graphs below.</div>
</div>
"""

CSS = """
.pp { font: 14px sans-serif; color: var(--st-text-color); max-width: 620px; margin: 0 auto; }
.row { display: flex; gap: 8px; align-items: center; }
.row button { padding: 2px 10px; border: 1px solid #999; border-radius: 6px; background: transparent;
  color: inherit; cursor: pointer; }
.pp input { flex: 1; accent-color: #ff4b4b; cursor: pointer; }
.info { margin: 2px 0 6px; font-size: 15px; }
.note { opacity: .7; font-size: 12px; margin-top: 4px; }
canvas { width: 100%; display: block; background: #222; }
"""

JS = """
const store = new WeakMap();

export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector('.pp');
  const cv = root.querySelector('canvas'), bar = root.querySelector('input');
  let S = store.get(cv);
  if (!S) {
    S = { src: null, img: null };
    store.set(cv, S);
    S.draw = () => {
      const d = S.data, i = Number(bar.value) - 1;
      root.querySelector('.info').textContent = 'Place ' + (i + 1) + ' of ' + d.places.length +
        ' \\u00b7 ' + d.places[i].um.toFixed(2) + ' \\u00b5m along the line \\u00b7 ' + d.places[i].value;
      if (!S.img || !cv.clientWidth) return;
      const k = window.devicePixelRatio || 1, scale = cv.clientWidth / S.img.width;
      const height = S.img.height * scale;
      cv.style.height = height + 'px';
      cv.width = cv.clientWidth * k; cv.height = height * k;
      const ctx = cv.getContext('2d');
      ctx.setTransform(k, 0, 0, k, 0, 0);
      ctx.drawImage(S.img, 0, 0, cv.clientWidth, height);
      const X = p => (p[0] + 0.5) * scale, Y = p => (p[1] + 0.5) * scale;
      const path = (pts, colour, width) => {
        ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
        pts.forEach((p, j) => j ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)));
        ctx.stroke();
      };
      d.lines.forEach(l => path(l, '#2a78d6', 1.5));
      const q = d.places[i];
      path(q.box, '#ffd400', 2);
      ctx.setLineDash([5, 4]); ctx.strokeStyle = '#ffd400'; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(X(q.centre), Y(q.centre), d.radius * scale, 0, 7); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#ffd400'; ctx.font = 'bold 13px sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('L', X(q.ends[0]), Y(q.ends[0])); ctx.fillText('R', X(q.ends[1]), Y(q.ends[1]));
      scaleBar(ctx, scale, cv.clientWidth, height, d.px);
    };
    bar.addEventListener('input', () => S.draw());
    // wait a moment, so that several quick steps redraw the graphs only once
    const send = () => {
      clearTimeout(S.timer);
      S.timer = setTimeout(() => S.emit('picked', Number(bar.value) - 1), 350);
    };
    const step = d => {
      bar.value = Number(bar.value) + d; S.draw(); send();
      bar.focus({ preventScroll: true });
    };
    bar.addEventListener('change', send);
    // Safari does not give a slider the keyboard focus on click, so arrows would do nothing
    bar.addEventListener('pointerdown', () => bar.focus({ preventScroll: true }));
    bar.addEventListener('pointerup', () => bar.focus({ preventScroll: true }));
    bar.addEventListener('keydown', e => {
      const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
      if (!d) return;
      e.preventDefault(); e.stopPropagation(); step(d);
    });
    root.querySelectorAll('button').forEach(b =>
      b.addEventListener('click', () => step(Number(b.dataset.d))));
    new ResizeObserver(() => S.draw()).observe(root);
  }
  S.data = data; S.emit = setTriggerValue;
  bar.min = 1; bar.max = data.places.length; bar.value = data.index + 1;
  if (S.src !== data.image) {
    S.src = data.image; S.img = null;
    const img = new Image();
    img.onload = () => { S.img = img; S.draw(); };
    img.src = data.image;
  }
  S.draw();
}
"""

_picker = st.components.v2.component("lamina_picker", html=HTML, css=CSS, js=scale_bar.JS + JS)


def place_picker(image_url, data, index, position_key):
    """data: app_logic.place_data(result). The choice is stored in
    st.session_state[position_key], counting from 1."""
    key = f"picker-{position_key}"

    def chosen():
        value = st.session_state[key].picked
        if value is not None:
            st.session_state[position_key] = int(value) + 1

    _picker(key=key, data=dict(data, image=image_url, index=index, px=st.session_state.get("lc-px")),
            on_picked_change=chosen)
