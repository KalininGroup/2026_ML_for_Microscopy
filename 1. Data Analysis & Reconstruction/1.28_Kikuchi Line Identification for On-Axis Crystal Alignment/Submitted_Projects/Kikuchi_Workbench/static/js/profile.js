/* Chart of one band: mean contrast across the band, measured and calculated. SVG, no library. */
(function (KV) {
  'use strict';
  const U = KV.ui;
  const COLORS = { measured: '#257de0', theory: '#f47230' }; // first two categorical slots of the palette
  const INK = { text: '#191919', soft: '#666666', grid: '#e7e7e7', base: '#c2c2c2' };
  const HEIGHT = 230, PAD = { left: 46, right: 12, top: 30, bottom: 38 };
  const NS = 'http://www.w3.org/2000/svg';

  function svg(tag, attrs, text) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /** Round tick values covering [lo, hi]. */
  function ticks(lo, hi, count) {
    const raw = (hi - lo) / count, power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw);
    const out = [];
    for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * step; k++) out.push(k * step);
    return { values: out, digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
  }

  /**
   * data: {x: px from the predicted centre line, measured, theory, bragg: full Bragg width in px}.
   * Contrast is shown in percent of the local intensity (it is a difference of logarithms).
   */
  function draw(box, data) {
    const series = [['measured', 'Measured', data.measured], ['theory', 'Calculated', data.theory]];
    const width = Math.max(300, box.clientWidth), x0 = PAD.left, x1 = width - PAD.right, y0 = HEIGHT - PAD.bottom, y1 = PAD.top;
    const all = series.flatMap(([, , v]) => v.filter((y) => y !== null)).map((y) => 100 * y);
    const lo = Math.min(0, ...all), hi = Math.max(0, ...all), room = 0.08 * (hi - lo || 1), yt = ticks(lo - room, hi + room, 5);
    const X = (v) => x0 + ((v - data.x[0]) / (data.x[data.x.length - 1] - data.x[0])) * (x1 - x0);
    const Y = (v) => y0 - ((v - (lo - room)) / (hi - lo + 2 * room)) * (y0 - y1);
    const s = svg('svg', { viewBox: `0 0 ${width} ${HEIGHT}`, width, height: HEIGHT, role: 'img', 'aria-label': 'Mean contrast across the band, measured and calculated' });
    const text = (x, y, value, attrs = {}) => s.append(svg('text', Object.assign({ x, y, fill: INK.soft, 'font-size': 11.5 }, attrs), value));
    for (const v of yt.values) {
      s.append(svg('line', { x1: x0, x2: x1, y1: Y(v), y2: Y(v), stroke: Math.abs(v) < 1e-9 ? INK.base : INK.grid, 'stroke-width': 1 }));
      text(x0 - 6, Y(v) + 4, U.number(v, yt.digits), { 'text-anchor': 'end' });
    }
    for (const v of ticks(data.x[0], data.x[data.x.length - 1], 8).values) text(X(v), y0 + 16, U.number(v, 0), { 'text-anchor': 'middle' });
    text((x0 + x1) / 2, HEIGHT - 5, 'Distance from the calculated centre line (px)', { 'text-anchor': 'middle' });
    for (const side of [-1, 1]) {
      const v = (side * data.bragg) / 2;
      if (v > data.x[0] && v < data.x[data.x.length - 1]) s.append(svg('line', { x1: X(v), x2: X(v), y1: y1, y2: y0, stroke: INK.soft, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }));
    }
    text(X(0), y1 - 8, `Bragg width ${data.bragg.toFixed(1)} px`, { 'text-anchor': 'middle' });
    for (const [name, , values] of series) {
      let d = '', pen = false;
      values.forEach((y, i) => { if (y === null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(data.x[i]).toFixed(1)},${Y(100 * y).toFixed(1)}`; pen = true; });
      s.append(svg('path', { d, fill: 'none', stroke: COLORS[name], 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    }
    const hair = svg('line', { y1, y2: y0, stroke: INK.soft, 'stroke-width': 1, visibility: 'hidden' });
    const tip = U.el('div', { class: 'chart-tip', hidden: true });
    s.append(hair);
    s.addEventListener('pointermove', (e) => {
      const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) * width) / r.width;
      const at = data.x[0] + ((px - x0) / (x1 - x0)) * (data.x[data.x.length - 1] - data.x[0]);
      const i = Math.max(0, Math.min(data.x.length - 1, Math.round((at - data.x[0]) / (data.x[1] - data.x[0]))));
      hair.setAttribute('x1', X(data.x[i]));
      hair.setAttribute('x2', X(data.x[i]));
      hair.setAttribute('visibility', 'visible');
      tip.replaceChildren(U.el('div', { class: 'tip-x', text: `${U.number(data.x[i], 2)} px` }), ...series.map(([name, label, values]) => U.el('div', {}, [
        U.el('span', { class: `line-key ${name}` }), U.el('strong', { text: values[i] === null ? '–' : `${U.number(100 * values[i], 1)} %` }), ` ${label}`])));
      tip.hidden = false;
      const left = (X(data.x[i]) * r.width) / width;
      tip.style.left = `${left > r.width - 150 ? left - 138 : left + 12}px`;
    });
    s.addEventListener('pointerleave', () => { hair.setAttribute('visibility', 'hidden'); tip.hidden = true; });
    const legend = U.el('div', { class: 'chart-legend' }, series.map(([name, label]) => U.el('span', {}, [U.el('span', { class: `line-key ${name}` }), label])));
    box.replaceChildren(legend, U.el('div', { class: 'chart-title', text: 'Band contrast (% of the local intensity)' }), s, tip);
  }

  KV.profileChart = draw;
})(window.KV = window.KV || {});
