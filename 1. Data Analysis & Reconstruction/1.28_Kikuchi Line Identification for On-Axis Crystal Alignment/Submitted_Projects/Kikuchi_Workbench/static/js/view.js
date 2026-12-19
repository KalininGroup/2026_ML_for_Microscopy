/* Drawing of a pattern: one or two pictures of the 512 x 512 frame, band curves, marks and labels.
 * All positions are image pixels (column, row); the view shows a square part of that plane.
 * Colours: measured = blue, calculated = orange.
 */
(function (KV) {
  'use strict';
  const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  const COLOR = { measured: '#257de0', theory: '#f47230', selected: '#ffd166', ink: '#191919', halo: 'rgba(255,255,255,0.92)' };
  const FRAME = { x0: -0.5, y0: -0.5, x1: 511.5, y1: 511.5 };

  class PatternView {
    /** handlers: pick(pixel), hover(pixel or null), dragStart(pixel) -> bool, drag(pixel), dragEnd() */
    constructor(canvas, handlers = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.rect = Object.assign({}, FRAME);
      this.scene = {};
      new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
      let dragging = false, moved = false;
      const at = (e) => { const r = canvas.getBoundingClientRect(); return this.toImage([e.clientX - r.left, e.clientY - r.top]); };
      canvas.addEventListener('pointerdown', (e) => {
        moved = false;
        dragging = !!(handlers.dragStart && handlers.dragStart(at(e)));
        if (dragging) canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener('pointermove', (e) => {
        if (dragging) { moved = true; handlers.drag(at(e)); } else if (handlers.hover) handlers.hover(at(e));
      });
      const stop = () => { if (dragging && moved && handlers.dragEnd) handlers.dragEnd(); dragging = false; };
      canvas.addEventListener('pointerup', stop);
      canvas.addEventListener('pointercancel', stop);
      canvas.addEventListener('pointerleave', () => { if (!dragging && handlers.hover) handlers.hover(null); });
      canvas.addEventListener('click', (e) => { if (!moved && handlers.pick) handlers.pick(at(e)); });
      this.resize();
    }

    resize() {
      const width = Math.floor(this.canvas.parentElement.clientWidth), dpr = window.devicePixelRatio || 1;
      if (!width || (width === this.size && dpr === this.dpr)) return;
      this.size = width;
      this.dpr = dpr;
      this.canvas.width = this.canvas.height = Math.round(width * dpr);
      this.draw();
    }

    get scale() { return this.size / (this.rect.x1 - this.rect.x0); } // screen px per image px
    toScreen([x, y]) { return [(x - this.rect.x0) * this.scale, (y - this.rect.y0) * this.scale]; }
    toImage([x, y]) { return [x / this.scale + this.rect.x0, y / this.scale + this.rect.y0]; }

    show(scene) { this.scene = scene; if (scene.rect) this.rect = scene.rect; this.draw(); }

    /**
     * scene: {rect, base, over, mode: 'fade' | 'swipe', amount: 0-1, curves: [from KV.theory.project], edges, centres, labels,
     *  selected: key of a band, lineColor, segments: [{ends, hkl}], circle: {centre, radius}, marks: [{kind, at, color, label}],
     *  axes: [{uvw, pixel}], degree: px per degree, empty: text}
     */
    draw() {
      if (!this.size) return;
      const { ctx, size, scene } = this;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size, size);
      this.picture(scene.base, 1);
      if (scene.over && scene.mode === 'swipe') {
        const x = scene.amount * size;
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, 0, size - x, size);
        ctx.clip();
        this.picture(scene.over, 1);
        ctx.restore();
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(x - 1, 0, 2, size);
      } else if (scene.over && scene.amount > 0) this.picture(scene.over, scene.amount);
      this.taken = []; // rectangles where no label may go
      if (scene.circle) this.circle(scene.circle);
      if (scene.segments) this.segments(scene.segments);
      if (scene.curves) this.curves(scene);
      for (const m of scene.marks || []) this.mark(m);
      if (scene.axes) this.axes(scene.axes);
      if (scene.curves && scene.labels) this.bandLabels(scene);
      if (scene.degree) this.scaleBar(scene.degree);
      if (scene.empty) this.message(scene.empty);
    }

    picture(image, alpha) {
      if (!image) return;
      const { ctx } = this, [x, y] = this.toScreen([-0.5, -0.5]);
      ctx.globalAlpha = alpha;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(image, x, y, 512 * this.scale, 512 * this.scale);
      ctx.globalAlpha = 1;
    }

    stroke(points, color, width, dash = []) {
      const { ctx } = this;
      ctx.beginPath();
      points.forEach((p, i) => { const [x, y] = this.toScreen(p); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.setLineDash(dash);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    circle({ centre, radius }) {
      const { ctx } = this, [x, y] = this.toScreen(centre);
      ctx.beginPath();
      ctx.arc(x, y, radius * this.scale, 0, 2 * Math.PI);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = '#8bb8ea';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    segments(list) {
      for (const s of list) this.stroke(s.ends, 'rgba(244, 114, 48, 0.85)', 1.4);
      for (const s of list) {
        const [a, b] = s.ends, t = 0.08, at = this.toScreen([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        this.label(PatternView.parts(s.hkl, '(', ')'), at[0], at[1], COLOR.ink, 12, true);
      }
    }

    curves(scene) {
      const color = scene.lineColor || COLOR.theory;
      for (const pass of [0, 1]) {
        for (const c of scene.curves) {
          const chosen = c.band.key === scene.selected;
          if (!c.visible || chosen !== (pass === 1)) continue;
          if (chosen) {
            for (const line of [...c.plus, ...c.minus]) { this.stroke(line, 'rgba(25,25,25,0.55)', 4.5); this.stroke(line, COLOR.selected, 2.4); }
            for (const line of c.center) this.stroke(line, COLOR.selected, 1.4, [7, 5]);
          } else {
            if (scene.edges) for (const line of [...c.plus, ...c.minus]) this.stroke(line, color, 1.3);
            if (scene.centres) for (const line of c.center) this.stroke(line, color, 1.1, [6, 5]);
          }
        }
      }
    }

    /** Indices drawn with overbars on a white halo; parts: [{text, bar}]. Returns the covered rectangle. */
    label(parts, cx, cy, color, size = 12, box = false) {
      const { ctx } = this;
      ctx.font = `${size}px ${FONT}`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      let w = 0;
      const placed = parts.map((p) => { const width = ctx.measureText(p.text).width, q = { ...p, x: w, width }; w += width + 1; return q; });
      w -= 1;
      const x0 = cx - w / 2, rect = { x: x0 - 3, y: cy - size * 0.75, w: w + 6, h: size * 1.4 };
      if (box) { ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillRect(rect.x, rect.y, rect.w, rect.h); }
      ctx.lineJoin = 'round';
      for (const halo of [true, false]) {
        ctx.strokeStyle = halo ? COLOR.halo : color;
        ctx.fillStyle = color;
        for (const p of placed) {
          ctx.lineWidth = 3.5;
          if (halo) ctx.strokeText(p.text, x0 + p.x, cy); else ctx.fillText(p.text, x0 + p.x, cy);
          if (p.bar) {
            ctx.lineWidth = halo ? 3 : 1;
            ctx.beginPath();
            ctx.moveTo(x0 + p.x, cy - size * 0.64);
            ctx.lineTo(x0 + p.x + p.width, cy - size * 0.64);
            ctx.stroke();
          }
        }
      }
      return rect;
    }

    static parts(hkl, open, close) {
      const gap = hkl.some((v) => Math.abs(v) > 9) ? '\u2009' : '';
      return [{ text: open }, ...hkl.map((v, i) => ({ text: (i ? gap : '') + Math.abs(v), bar: v < 0 })), { text: close }];
    }

    free(r) {
      if (r.x < 2 || r.y < 2 || r.x + r.w > this.size - 2 || r.y + r.h > this.size - 2) return false;
      return !this.taken.some((q) => r.x < q.x + q.w && q.x < r.x + r.w && r.y < q.y + q.h && q.y < r.y + r.h);
    }

    bandLabels(scene) {
      const { ctx } = this;
      ctx.font = `12px ${FONT}`;
      const order = scene.curves.filter((c) => c.visible).sort((a, b) => (b.band.key === scene.selected) - (a.band.key === scene.selected));
      for (const c of order) {
        const lines = c.center.length ? c.center : [...c.plus, ...c.minus];
        const parts = PatternView.parts(c.band.hkl, '(', ')'), w = parts.reduce((s, p) => s + ctx.measureText(p.text).width + 1, 5), h = 17;
        for (const [p, t] of this.anchors(lines)) {
          const off = (Math.abs(t[1]) * w + Math.abs(t[0]) * h) / 2 + 4;
          const spot = [1, -1].map((side) => [p[0] - t[1] * off * side, p[1] + t[0] * off * side]).find(([x, y]) => this.free({ x: x - w / 2, y: y - h / 2, w, h }));
          if (!spot) continue;
          this.taken.push(this.label(parts, spot[0], spot[1], COLOR.ink));
          break;
        }
      }
    }

    /** Candidate label positions along the longest line: [screen point, unit tangent]. */
    anchors(lines) {
      let best = null;
      for (const line of lines) {
        const px = line.map((p) => this.toScreen(p)), along = [0];
        for (let i = 1; i < px.length; i++) along.push(along[i - 1] + Math.hypot(px[i][0] - px[i - 1][0], px[i][1] - px[i - 1][1]));
        if (!best || along[along.length - 1] > best.length) best = { px, along, length: along[along.length - 1] };
      }
      if (!best || best.length < 30) return [];
      return [0.9, 0.1, 0.78, 0.22, 0.66, 0.34, 0.54].map((f) => {
        const target = f * best.length, i = Math.max(1, best.along.findIndex((v) => v >= target)), a = best.px[i - 1], b = best.px[i];
        const step = best.along[i] - best.along[i - 1] || 1, t = (target - best.along[i - 1]) / step;
        return [[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], [(b[0] - a[0]) / step, (b[1] - a[1]) / step]];
      });
    }

    mark({ kind, at, color, label }) {
      const { ctx } = this, [x, y] = this.toScreen(at), r = kind === 'ring' ? 9 : kind === 'cross' ? 8 : kind === 'diamond' ? 8 : 5;
      if (x < -20 || y < -20 || x > this.size + 20 || y > this.size + 20) return;
      const path = () => {
        ctx.beginPath();
        if (kind === 'ring') ctx.arc(x, y, r, 0, 2 * Math.PI);
        else if (kind === 'cross') { ctx.moveTo(x - r, y); ctx.lineTo(x + r, y); ctx.moveTo(x, y - r); ctx.lineTo(x, y + r); }
        else if (kind === 'x') { ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x - r, y + r); ctx.lineTo(x + r, y - r); }
        else if (kind === 'square') ctx.rect(x - r, y - r, 2 * r, 2 * r);
        else if (kind === 'triangle') { ctx.moveTo(x, y - r - 1); ctx.lineTo(x + r + 1, y + r); ctx.lineTo(x - r - 1, y + r); ctx.closePath(); }
        else { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); } // diamond
      };
      for (const [c, w] of [['#ffffff', 4.5], [color, 2.2]]) { ctx.strokeStyle = c; ctx.lineWidth = w; path(); ctx.stroke(); }
      this.taken.push({ x: x - r - 2, y: y - r - 2, w: 2 * r + 4, h: 2 * r + 4 });
      if (label) this.taken.push(this.label(label, x, Math.min(y + r + 11, this.size - 10), COLOR.ink));
    }

    axes(list) {
      const { ctx } = this;
      for (const a of list) {
        const [x, y] = this.toScreen(a.pixel);
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
        ctx.fillStyle = COLOR.theory;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fill();
        const r = { x: x - 22, y: y + 4, w: 44, h: 16 };
        this.taken.push({ x: x - 5, y: y - 5, w: 10, h: 10 });
        if (this.free(r)) this.taken.push(this.label(PatternView.parts(a.uvw, '[', ']'), x, y + 13, COLOR.ink, 11.5));
      }
    }

    scaleBar(degree) {
      const { ctx, size } = this, step = [0.5, 1, 2, 5, 10, 20].find((s) => s * degree * this.scale >= 46) || 20;
      const w = step * degree * this.scale, x1 = size - 14, x0 = x1 - w, y = size - 14;
      ctx.fillStyle = 'rgba(255,255,255,0.85)';
      ctx.fillRect(x0 - 6, y - 20, w + 12, 27);
      ctx.strokeStyle = COLOR.ink;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, y - 4); ctx.lineTo(x0, y); ctx.lineTo(x1, y); ctx.lineTo(x1, y - 4);
      ctx.stroke();
      ctx.fillStyle = COLOR.ink;
      ctx.font = `11.5px ${FONT}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(`${step}°`, (x0 + x1) / 2, y - 7);
    }

    message(text) {
      const { ctx, size } = this;
      ctx.fillStyle = '#5b6672';
      ctx.font = `14px ${FONT}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      text.split('\n').forEach((line, i, all) => ctx.fillText(line, size / 2, size / 2 + (i - (all.length - 1) / 2) * 22));
    }
  }

  KV.PatternView = PatternView;
  KV.viewColors = COLOR;
  KV.FRAME = FRAME;
})(window.KV = window.KV || {});
