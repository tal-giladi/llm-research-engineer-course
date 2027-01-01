// Small DOM helpers shared by the module-22 simulations. No framework, no network.

export function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'html') n.innerHTML = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}

const SVGNS = 'http://www.w3.org/2000/svg';
export function svg(tag, attrs = {}, ...kids) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) {
    if (k === 'text') n.textContent = v; else n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c) n.append(c);
  return n;
}

// ---------- formatting ----------
export const fmt = {
  bytes(b) {
    const a = Math.abs(b);
    if (a >= 1e12) return (b / 1e12).toFixed(2) + ' TB';
    if (a >= 1e9) return (b / 1e9).toFixed(a >= 1e11 ? 0 : 1) + ' GB';
    if (a >= 1e6) return (b / 1e6).toFixed(1) + ' MB';
    if (a >= 1e3) return (b / 1e3).toFixed(1) + ' KB';
    return b.toFixed(0) + ' B';
  },
  time(s) {
    const a = Math.abs(s);
    if (a === 0) return '0';
    if (a < 1e-3) return (s * 1e6).toFixed(a < 1e-5 ? 1 : 0) + ' µs';
    if (a < 1) return (s * 1e3).toFixed(a < 1e-2 ? 2 : 1) + ' ms';
    if (a < 120) return s.toFixed(2) + ' s';
    if (a < 7200) return (s / 60).toFixed(1) + ' min';
    if (a < 172800) return (s / 3600).toFixed(1) + ' h';
    return (s / 86400).toFixed(1) + ' days';
  },
  num(x, d = 0) {
    const a = Math.abs(x);
    if (a >= 1e12) return (x / 1e12).toFixed(2) + 'T';
    if (a >= 1e9) return (x / 1e9).toFixed(2) + 'B';
    if (a >= 1e6) return (x / 1e6).toFixed(2) + 'M';
    if (a >= 1e4) return (x / 1e3).toFixed(1) + 'k';
    return x.toFixed(d);
  },
  pct(x, d = 1) { return (100 * x).toFixed(d) + '%'; },
  money(x) { return '$' + (x >= 1e6 ? (x / 1e6).toFixed(2) + 'M' : x >= 1e4 ? (x / 1e3).toFixed(1) + 'k' : x.toFixed(2)); },
};

// ---------- state from the URL (?tp=8&pp=4) so lessons can link to a scenario ----------
// docsify lowercases links in lessons, so names match in any case.
export function urlParams(defaults) {
  const names = new Map(Object.keys(defaults).map((k) => [k.toLowerCase(), k]));
  const found = new Map();
  let q;
  try { q = new URLSearchParams(location.search); } catch { return found; }
  for (const [k, v] of q) { const name = names.get(k.toLowerCase()); if (name) found.set(name, v); }
  return found;
}

export function readParams(defaults) {
  const out = { ...defaults };
  for (const [k, v] of urlParams(defaults)) {
    const d = defaults[k];
    out[k] = typeof d === 'number' ? Number(v) : typeof d === 'boolean' ? (v === '1' || v === 'true') : v;
  }
  return out;
}

export function paramString(state, keys) {
  return keys.map((k) => `${k}=${encodeURIComponent(typeof state[k] === 'boolean' ? (state[k] ? 1 : 0) : state[k])}`).join('&');
}

// ---------- controls ----------
// fields: [{key, label, type:'select'|'number'|'range'|'check', options:[[value,label]], min,max,step, help, group}]
let uid = 0;
export function controls(container, fields, state, onChange) {
  container.replaceChildren();
  let group = null, box = container;
  const inputs = {};
  for (const f of fields) {
    if (f.group && f.group !== group) {
      group = f.group;
      box = el('fieldset', {}, el('legend', { text: group }));
      container.append(box);
    }
    const id = 'f' + (++uid);
    let input;
    if (f.type === 'select') {
      input = el('select', { id });
      for (const [v, l] of f.options) input.append(el('option', { value: v, text: l }));
      input.value = String(state[f.key]);
      input.addEventListener('change', () => {
        const opt = f.options.find(([v]) => String(v) === input.value);
        state[f.key] = typeof opt[0] === 'number' ? Number(input.value) : input.value;
        onChange(f.key);
      });
    } else if (f.type === 'check') {
      input = el('input', { id, type: 'checkbox' });
      input.checked = !!state[f.key];
      input.addEventListener('change', () => { state[f.key] = input.checked; onChange(f.key); });
    } else if (f.type === 'range') {
      const out = el('output', { for: id, text: f.show ? f.show(state[f.key]) : state[f.key] });
      input = el('input', { id, type: 'range', min: f.min, max: f.max, step: f.step || 1 });
      input.value = state[f.key];
      input.addEventListener('input', () => { state[f.key] = Number(input.value); out.textContent = f.show ? f.show(state[f.key]) : state[f.key]; onChange(f.key); });
      const row = el('div', { class: 'field' }, el('label', { for: id, text: f.label }), el('div', { class: 'range' }, input, out));
      if (f.help) row.append(el('small', { text: f.help }));
      box.append(row); inputs[f.key] = input; continue;
    } else {
      input = el('input', { id, type: 'number', min: f.min, max: f.max, step: f.step || 'any', inputmode: 'decimal' });
      input.value = state[f.key];
      input.addEventListener('change', () => {
        let v = Number(input.value);
        if (!Number.isFinite(v)) v = state[f.key];
        if (f.min !== undefined) v = Math.max(f.min, v);
        if (f.max !== undefined) v = Math.min(f.max, v);
        input.value = v; state[f.key] = v; onChange(f.key);
      });
    }
    const row = f.type === 'check'
      ? el('div', { class: 'field check' }, input, el('label', { for: id, text: f.label }))
      : el('div', { class: 'field' }, el('label', { for: id, text: f.label }), input);
    if (f.help) row.append(el('small', { text: f.help }));
    box.append(row);
    inputs[f.key] = input;
  }
  return inputs;
}

// ---------- outputs ----------
export function stat(label, value, tone = '') {
  return el('div', { class: 'stat ' + tone }, el('div', { class: 'v', text: value }), el('div', { class: 'l', text: label }));
}

export function stats(items) {
  return el('div', { class: 'stats' }, items.map(([l, v, t]) => stat(l, v, t)));
}

export function table(head, rows, opts = {}) {
  return el('div', { class: 'tablewrap' }, el('table', {},
    el('thead', {}, el('tr', {}, head.map((h) => el('th', { scope: 'col', text: h })))),
    el('tbody', {}, rows.map((r, i) => el('tr', { class: opts.highlight === i ? 'hl' : '' }, r.map((c) => (c instanceof Node ? el('td', {}, c) : el('td', { text: c }))))))));
}

export function messages(errors, warns) {
  const box = el('div', { class: 'msgs', role: 'status', 'aria-live': 'polite' });
  for (const e of errors) box.append(el('div', { class: 'msg err', text: '✖ ' + e }));
  for (const w of warns) box.append(el('div', { class: 'msg warn', text: '⚠ ' + w }));
  return box;
}

export const PALETTE = ['#2a6fdb', '#e8833a', '#2e9e6b', '#c24c8f', '#8a63d2', '#d4a514', '#4fa3b8', '#9c6644', '#7a7f8a'];

// Horizontal stacked bar against a capacity line. segs: [[label, value]]
export function stackBar(segs, capacity, unit = fmt.bytes) {
  const total = segs.reduce((a, [, v]) => a + Math.max(0, v), 0);
  const scale = Math.max(total, capacity) || 1;
  const bar = el('div', { class: 'stackbar', role: 'img', 'aria-label': segs.map(([l, v]) => `${l} ${unit(v)}`).join(', ') + ` of ${unit(capacity)}` });
  segs.forEach(([l, v], i) => {
    if (v <= 0) return;
    bar.append(el('div', { class: 'seg', style: `width:${(100 * v / scale).toFixed(3)}%;background:${PALETTE[i % PALETTE.length]}`, title: `${l}: ${unit(v)}` }));
  });
  if (capacity) bar.append(el('div', { class: 'cap', style: `left:${(100 * capacity / scale).toFixed(3)}%`, title: 'capacity ' + unit(capacity) }));
  const legend = el('div', { class: 'legend' }, segs.filter(([, v]) => v > 0).map(([l, v]) => {
    const i = segs.findIndex((s) => s[0] === l);
    return el('span', {}, el('i', { style: `background:${PALETTE[i % PALETTE.length]}` }), `${l} ${unit(v)}`);
  }));
  if (capacity) legend.append(el('span', { class: total > capacity ? 'over' : '' }, el('i', { class: 'capkey' }), `capacity ${unit(capacity)} — ${total > capacity ? 'DOES NOT FIT' : fmt.pct(total / capacity, 0) + ' used'}`));
  return el('div', { class: 'stackwrap' }, bar, legend);
}

// Line chart. series: [{name, pts:[[x,y]], color?, dash?}]
export function lineChart(series, { w = 640, h = 260, xlabel = '', ylabel = '', logx = false, logy = false, xfmt = String, yfmt = String, marks = [] } = {}) {
  const pad = { l: 64, r: 12, t: 12, b: 40 };
  const all = series.flatMap((s) => s.pts).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  if (!all.length) return el('div');
  const tx = (v) => (logx ? Math.log10(v) : v), ty = (v) => (logy ? Math.log10(Math.max(v, 1e-12)) : v);
  let [x0, x1] = [Math.min(...all.map((p) => tx(p[0]))), Math.max(...all.map((p) => tx(p[0])))];
  let [y0, y1] = [Math.min(0, ...all.map((p) => ty(p[1]))), Math.max(...all.map((p) => ty(p[1])))];
  if (logy) y0 = Math.min(...all.map((p) => ty(p[1])));
  if (x1 === x0) x1 = x0 + 1; if (y1 === y0) y1 = y0 + 1;
  const X = (v) => pad.l + (tx(v) - x0) / (x1 - x0) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - (ty(v) - y0) / (y1 - y0) * (h - pad.t - pad.b);
  const g = svg('svg', { viewBox: `0 0 ${w} ${h}`, class: 'chart', role: 'img', 'aria-label': `${ylabel} vs ${xlabel}` });
  for (let i = 0; i <= 4; i++) {
    const yv = y0 + (y1 - y0) * i / 4; const yy = h - pad.b - i / 4 * (h - pad.t - pad.b);
    g.append(svg('line', { x1: pad.l, x2: w - pad.r, y1: yy, y2: yy, class: 'grid' }));
    g.append(svg('text', { x: pad.l - 6, y: yy + 4, 'text-anchor': 'end', class: 'tick', text: yfmt(logy ? 10 ** yv : yv) }));
  }
  const xt = [...new Set(series.flatMap((s) => s.pts.map((p) => p[0])))].sort((a, b) => a - b);
  const step = Math.max(1, Math.ceil(xt.length / 8));
  xt.forEach((xv, i) => { if (i % step === 0) g.append(svg('text', { x: X(xv), y: h - pad.b + 16, 'text-anchor': 'middle', class: 'tick', text: xfmt(xv) })); });
  g.append(svg('text', { x: (w + pad.l) / 2, y: h - 6, 'text-anchor': 'middle', class: 'axl', text: xlabel }));
  g.append(svg('text', { x: 12, y: h / 2, transform: `rotate(-90 12 ${h / 2})`, 'text-anchor': 'middle', class: 'axl', text: ylabel }));
  for (const mk of marks) g.append(svg('line', { x1: X(mk.x), x2: X(mk.x), y1: pad.t, y2: h - pad.b, class: 'mark' }));
  series.forEach((s, i) => {
    const pts = s.pts.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
    const d = pts.map(([x, y], j) => `${j ? 'L' : 'M'}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join('');
    const col = s.color || PALETTE[i % PALETTE.length];
    g.append(svg('path', { d, fill: 'none', stroke: col, 'stroke-width': 2.2, 'stroke-dasharray': s.dash || null }));
    for (const [x, y] of pts.length < 40 ? pts : []) g.append(svg('circle', { cx: X(x), cy: Y(y), r: 3, fill: col }));
  });
  const legend = el('div', { class: 'legend' }, series.map((s, i) => el('span', {}, el('i', { style: `background:${s.color || PALETTE[i % PALETTE.length]}` }), s.name)));
  return el('div', { class: 'chartwrap' }, g, legend);
}

// Gantt rows: [{label, blocks:[{start, end, kind, text}]}], kinds map to colors
export function gantt(rows, { kinds = {}, total, unitLabel = '', w = 900, rowH = 22 } = {}) {
  const pad = { l: 70, r: 8, t: 6, b: 22 };
  const T = total || Math.max(...rows.flatMap((r) => r.blocks.map((b) => b.end)), 1);
  const H = pad.t + rows.length * rowH + pad.b;
  const X = (t) => pad.l + t / T * (w - pad.l - pad.r);
  const g = svg('svg', { viewBox: `0 0 ${w} ${H}`, class: 'chart gantt', role: 'img', 'aria-label': 'timeline' });
  rows.forEach((r, i) => {
    const y = pad.t + i * rowH;
    g.append(svg('text', { x: pad.l - 6, y: y + rowH * 0.68, 'text-anchor': 'end', class: 'tick', text: r.label }));
    g.append(svg('rect', { x: pad.l, y: y + 2, width: w - pad.l - pad.r, height: rowH - 4, class: 'lane' }));
    for (const b of r.blocks) {
      const k = kinds[b.kind] || { color: '#999' };
      const bw = Math.max(0.5, X(b.end) - X(b.start));
      g.append(svg('rect', { x: X(b.start), y: y + 2, width: bw, height: rowH - 4, fill: k.color, opacity: k.opacity || 1 },
        svg('title', { text: `${k.label || b.kind} ${b.text || ''}` })));
      if (b.text && bw > 14) g.append(svg('text', { x: X(b.start) + bw / 2, y: y + rowH * 0.68, 'text-anchor': 'middle', class: 'blk', text: b.text }));
    }
  });
  g.append(svg('text', { x: w - pad.r, y: H - 6, 'text-anchor': 'end', class: 'tick', text: unitLabel }));
  const legend = el('div', { class: 'legend' }, Object.values(kinds).map((k) => el('span', {}, el('i', { style: `background:${k.color}` }), k.label)));
  return el('div', { class: 'chartwrap' }, g, legend);
}

// Page shell: header with title, reference lessons and the "educational model" label.
export function shell({ title, refs, intro }) {
  document.title = title + ' (educational model)';
  const root = document.getElementById('app');
  const ctl = el('aside', { class: 'controls', 'aria-label': 'Settings' });
  const out = el('section', { class: 'results', 'aria-label': 'Results' });
  root.replaceChildren(
    el('header', {},
      el('h1', { text: title }),
      el('p', { class: 'badge', text: 'Educational model — analytic estimates, not measurements' }),
      refs ? el('p', { class: 'refs', text: 'Assumes: ' + refs }) : null,
      intro ? el('p', { class: 'intro', text: intro }) : null),
    el('div', { class: 'layout' }, ctl, out),
  );
  return { ctl, out };
}

export function section(title, ...kids) {
  return el('div', { class: 'card' }, el('h2', { text: title }), ...kids);
}
