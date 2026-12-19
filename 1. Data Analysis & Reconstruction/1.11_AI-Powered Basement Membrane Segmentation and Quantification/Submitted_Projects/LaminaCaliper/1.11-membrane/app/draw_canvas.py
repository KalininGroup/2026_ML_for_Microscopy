"""Zoomable canvas for drawing polylines (or a scale-bar segment) on an image.

A small Streamlit v2 component, so no third-party drawing package is needed.
All coordinates exchanged with Python are native image pixels (x = column, y = row).
"""
import streamlit as st

import scale_bar

HTML = """
<div class="lc">
  <div class="bar">
    <button data-a="undo">Undo</button>
    <button data-a="new">New line</button>
    <button data-a="delpoint">Delete point</button>
    <button data-a="delline">Delete line</button>
    <button data-a="clear">Clear</button>
    <button data-a="fit">Fit view</button>
    <span class="hint"></span>
  </div>
  <canvas></canvas>
</div>
"""

CSS = """
.lc { font: 14px sans-serif; color: var(--st-text-color); }
.bar { display: flex; gap: 6px; align-items: center; margin-bottom: 6px; flex-wrap: wrap; }
.bar button { padding: 4px 10px; border: 1px solid #999; border-radius: 6px;
  background: transparent; color: inherit; cursor: pointer; }
.hint { opacity: .7; }
canvas { width: 100%; height: 620px; background: #222; cursor: crosshair; touch-action: none; outline: none; }
"""

JS = """
const store = new WeakMap();

export default function ({ data, parentElement, setStateValue }) {
  const root = parentElement.querySelector('.lc');
  const cv = root.querySelector('canvas');
  const ctx = cv.getContext('2d');
  let S = store.get(cv);
  if (!S) {
    // start from what was drawn before (the canvas is rebuilt when you switch screens)
    S = { lines: data.lines.map(l => l.map(p => p.slice())), auto: data.auto.slice(),
          sel: null, history: [], segment: data.segment.slice(), scale: 1, tx: 0, ty: 0,
          src: null, img: null, down: null };
    store.set(cv, S);
    // the last line is the one a click in empty space extends; never a proposed one
    const ensureActive = () => {
      if (!S.lines.length || S.auto[S.auto.length - 1]) { S.lines.push([]); S.auto.push(false); }
    };
    ensureActive();
    const snapshot = () => {
      S.history.push(JSON.stringify([S.lines, S.auto]));
      if (S.history.length > 200) S.history.shift();
    };

    const fit = () => {
      if (!S.img) return;
      S.scale = Math.min(cv.clientWidth / S.img.width, cv.clientHeight / S.img.height);
      S.tx = (cv.clientWidth - S.img.width * S.scale) / 2;
      S.ty = (cv.clientHeight - S.img.height * S.scale) / 2;
    };
    // pixel i covers [i, i + 1) on the canvas, so its centre is at i + 0.5
    const X = x => S.tx + (x + 0.5) * S.scale, Y = y => S.ty + (y + 0.5) * S.scale;
    const path = (pts, colour, width) => {
      ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
      pts.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
      ctx.stroke();
    };
    const dot = (p, colour, r) => {
      ctx.fillStyle = colour; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r, 0, 7); ctx.fill();
    };

    S.draw = () => {
      const k = window.devicePixelRatio || 1;
      cv.width = cv.clientWidth * k; cv.height = cv.clientHeight * k;
      ctx.setTransform(k, 0, 0, k, 0, 0);
      ctx.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
      if (!S.img) return;
      ctx.imageSmoothingEnabled = S.scale < 1;
      ctx.drawImage(S.img, S.tx, S.ty, S.img.width * S.scale, S.img.height * S.scale);
      const o = S.data.overlay;
      if (o) {
        o.ticks.forEach(t => path([[t[0], t[1]], [t[2], t[3]]],
          t[4] === 2 ? '#ff2fd0' : t[4] ? 'rgba(42,120,214,.45)' : 'rgba(235,104,52,.95)',
          t[4] === 2 ? 3 : 1));
        o.dots.forEach(p => dot(p, '#7ec3ff', 1.8));
        const h = o.highlight;
        path([[h[0], h[1]], [h[2], h[3]]], '#ffe000', 3);
      }
      (S.data.reference || []).forEach(l => path(l, '#2fd158', 2.5));
      // violet = proposed automatically, yellow = drawn by hand
      S.lines.forEach((l, n) => {
        const colour = S.auto[n] ? '#b266ff' : '#ffd400';
        path(l, colour, S.auto[n] ? 2.5 : 1.5);
        l.forEach(p => { dot(p, '#000', 4.5); dot(p, colour, 3.5); });   // draggable points
      });
      if (S.sel && S.data.mode !== 'calibrate') {
        const p = S.lines[S.sel.l][S.sel.i];
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath();
        ctx.arc(X(p[0]), Y(p[1]), 7, 0, 7); ctx.stroke();
      }
      if (S.segment.length) { path(S.segment, '#ff3fd0', 2); S.segment.forEach(p => dot(p, '#ff3fd0', 4)); }
      scaleBar(ctx, S.scale, cv.clientWidth, cv.clientHeight, S.data.px);
    };
    S.fit = fit;

    const send = () => {
      if (S.data.mode === 'calibrate') S.emit('segment', S.segment);
      else {
        const keep = S.lines.map((l, n) => n).filter(n => S.lines[n].length > 1);
        S.emit('lines', { l: keep.map(n => S.lines[n]), a: keep.map(n => S.auto[n]) });
      }
    };
    const toImage = p => [Math.round(((p[0] - S.tx) / S.scale - 0.5) * 10) / 10,
                          Math.round(((p[1] - S.ty) / S.scale - 0.5) * 10) / 10];
    const hitPoint = p => {
      let best = null, d = 7;
      S.lines.forEach((l, n) => l.forEach((q, i) => {
        const e = Math.hypot(X(q[0]) - p[0], Y(q[1]) - p[1]);
        if (e < d) { d = e; best = { l: n, i: i }; }
      }));
      return best;
    };
    const hitSegment = p => {
      let best = null, d = 5;
      S.lines.forEach((l, n) => l.slice(1).forEach((b, i) => {
        const ax = X(l[i][0]), ay = Y(l[i][1]), dx = X(b[0]) - ax, dy = Y(b[1]) - ay;
        const u = Math.max(0, Math.min(1, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy || 1)));
        const e = Math.hypot(ax + u * dx - p[0], ay + u * dy - p[1]);
        if (e < d) { d = e; best = { l: n, i: i }; }
      }));
      return best;
    };
    const removeLine = n => { S.lines.splice(n, 1); S.auto.splice(n, 1); };
    const remove = what => {
      if (!S.sel) return;
      snapshot();
      if (what === 'delline') removeLine(S.sel.l);
      else {
        S.lines[S.sel.l].splice(S.sel.i, 1);
        if (S.lines[S.sel.l].length < 2) removeLine(S.sel.l);
      }
      S.sel = null; ensureActive(); S.draw(); send();
    };
    cv.tabIndex = 0;
    cv.addEventListener('keydown', e => {
      if (e.key !== 'Delete' && e.key !== 'Backspace') return;
      e.preventDefault(); remove('delpoint');
    });
    const at = e => { const b = cv.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };

    cv.addEventListener('pointerdown', e => {
      cv.setPointerCapture(e.pointerId);
      cv.focus({ preventScroll: true });
      S.down = { p: at(e), tx: S.tx, ty: S.ty, moved: false,
                 hit: S.data.mode === 'calibrate' ? null : hitPoint(at(e)) };
    });
    cv.addEventListener('pointermove', e => {
      if (!S.down) return;
      const p = at(e), dx = p[0] - S.down.p[0], dy = p[1] - S.down.p[1];
      if (Math.hypot(dx, dy) > 4) S.down.moved = true;
      if (!S.down.moved) return;
      const h = S.down.hit;
      if (h) {                                     // drag one point
        if (!S.down.saved) { snapshot(); S.down.saved = true; S.sel = h; }
        S.lines[h.l][h.i] = toImage(p);
      } else { S.touched = true; S.tx = S.down.tx + dx; S.ty = S.down.ty + dy; }
      S.draw();
    });
    cv.addEventListener('pointerup', e => {
      const d = S.down; S.down = null;
      if (d && d.moved && d.hit) { S.draw(); send(); return; }
      if (!d || d.moved || !S.img) return;
      if (d.hit) { S.sel = d.hit; S.draw(); return; }
      const p = at(e);
      const x = (p[0] - S.tx) / S.scale - 0.5, y = (p[1] - S.ty) / S.scale - 0.5;
      if (x < -0.5 || y < -0.5 || x > S.img.width - 0.5 || y > S.img.height - 0.5) return;
      const pt = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
      if (S.data.mode === 'calibrate') S.segment = S.segment.length === 1 ? [S.segment[0], pt] : [pt];
      else {
        const seg = hitSegment(p);
        snapshot();
        if (seg) {                                 // insert a point into a line
          S.lines[seg.l].splice(seg.i + 1, 0, pt);
          S.sel = { l: seg.l, i: seg.i + 1 };
        } else {
          const s = S.sel, l = s && S.lines[s.l];
          if (l && l.length > 1 && s.i === 0) l.unshift(pt);            // extend the chosen end
          else if (l && s.i === l.length - 1) { l.push(pt); S.sel = { l: s.l, i: l.length - 1 }; }
          else { S.lines[S.lines.length - 1].push(pt); S.sel = null; }
        }
      }
      S.draw(); send();
    });
    cv.addEventListener('wheel', e => {
      if (!e.ctrlKey && !e.metaKey) return;        // a plain wheel scrolls the page
      e.preventDefault();
      const p = at(e), z = Math.exp(-e.deltaY * 0.0015);
      const next = Math.min(40, Math.max(0.1, S.scale * z));
      S.tx = p[0] - (p[0] - S.tx) * next / S.scale;
      S.ty = p[1] - (p[1] - S.ty) * next / S.scale;
      S.scale = next; S.touched = true; S.draw();
    }, { passive: false });
    root.querySelector('.bar').addEventListener('click', e => {
      const a = e.target.dataset.a;
      if (!a) return;
      if (a === 'fit') { S.touched = false; S.fit(); S.draw(); return; }
      if (S.data.mode === 'calibrate') {
        if (a === 'undo') S.segment = S.segment.slice(0, -1);
        else if (a === 'clear') S.segment = [];
      }
      else if (a === 'delpoint' || a === 'delline') { remove(a); return; }
      else if (a === 'clear') { snapshot(); S.lines = [[]]; S.auto = [false]; S.sel = null; }
      else if (a === 'new') {
        S.sel = null;
        if (S.lines[S.lines.length - 1].length) { S.lines.push([]); S.auto.push(false); }
      }
      else if (a === 'undo') {
        const last = S.history.pop();
        if (!last) return;
        [S.lines, S.auto] = JSON.parse(last); S.sel = null;
      }
      S.draw(); send();
    });
    // keep the whole image in view until the user zooms or moves it
    new ResizeObserver(() => { if (!S.touched) S.fit(); S.draw(); }).observe(cv);
  }

  S.data = data; S.emit = setStateValue;
  ['new', 'delpoint', 'delline'].forEach(a =>          // nothing to edit while calibrating
    root.querySelector(`[data-a="${a}"]`).style.display = data.mode === 'calibrate' ? 'none' : '');
  root.querySelector('.hint').textContent = data.mode === 'calibrate'
    ? 'Click the two ends of the scale bar. Zoom: pinch or Ctrl/Cmd + wheel. Move: drag.'
    : 'Zoom: pinch or Ctrl/Cmd + wheel. Click along the MIDDLE of the membrane. Drag a point to move it; click a point to select it, then Delete; click on a line to add a point. Violet: proposed automatically.';
  if (S.src !== data.image) {
    S.src = data.image;
    const img = new Image();
    img.onload = () => { S.img = img; S.touched = false; S.fit(); S.draw(); };
    img.src = data.image;
  }
  S.draw();
}
"""

_canvas = st.components.v2.component("lamina_canvas", html=HTML, css=CSS, js=scale_bar.JS + JS)


def draw_canvas(image_url, mode, overlay, key, lines, segment, reference=None, auto=None):
    """Returns (lines, segment, auto): polylines, the calibration segment drawn so far and, per
    line, whether it was proposed automatically.

    reference: polylines only shown (green), never editable - the expert's line."""
    auto = list(auto) if auto is not None else [False] * len(lines)
    res = _canvas(key=key, data=dict(image=image_url, mode=mode, overlay=overlay,
                                     lines=lines, auto=auto, segment=segment,
                                     reference=reference, px=st.session_state.get("lc-px")),
                  default=dict(lines=dict(l=lines, a=auto), segment=segment),
                  on_lines_change=lambda: None, on_segment_change=lambda: None)
    value = res.lines or dict(l=[], a=[])
    return value["l"], res.segment or [], value["a"]
