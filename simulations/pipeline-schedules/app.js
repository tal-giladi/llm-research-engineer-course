// 21.4 Pipeline schedules: an event simulation of GPipe, 1F1B, interleaved 1F1B and zero-bubble (ZB-H1).
import { el, fmt, controls, stats, table, gantt, section, shell, messages } from '../common/ui.js';
import { initState } from '../common/fields.js';

const D = { schedule: '1f1b', p: 4, m: 8, v: 2, comm: 0.05, lastExtra: 0.0, bwdRatio: 2, zbExtra: 0 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Pipeline schedules — bubble, memory and order', refs: '09.3 §3 (bubble (S−1)/(m+S−1), activation memory, load balance), 07.2 (micro-batches)' });

function fields() {
  return [
    { key: 'schedule', label: 'Schedule', type: 'select', group: 'Pipeline', options: [['gpipe', 'GPipe (all forward, then all backward)'], ['1f1b', '1F1B (one forward, one backward)'], ['interleaved', 'Interleaved 1F1B (virtual stages)'], ['zb', 'Zero-bubble family (split backward)']] },
    { key: 'p', label: 'Pipeline stages (GPUs)', type: 'select', group: 'Pipeline', options: [2, 3, 4, 6, 8, 12, 16].map((x) => [x, String(x)]) },
    { key: 'm', label: 'Micro-batches per step', type: 'select', group: 'Pipeline', options: [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64].map((x) => [x, String(x)]) },
    { key: 'v', label: 'Virtual stages per GPU (interleaved)', type: 'select', group: 'Pipeline', options: [1, 2, 3, 4].map((x) => [x, String(x)]) },
    { key: 'zbExtra', label: 'Zero-bubble: extra micro-batches of activations allowed', type: 'range', min: 0, max: 8, group: 'Pipeline', help: '0 = same activation memory as 1F1B (ZB-H1 budget). More memory lets weight-grad work fill more of the bubble (ZB-H2 direction).' },
    { key: 'bwdRatio', label: 'Backward / forward time', type: 'range', min: 1.5, max: 3, step: 0.1, group: 'Costs', help: '2 without recompute, ≈3 with full recompute.' },
    { key: 'comm', label: 'Stage-to-stage send (× forward time)', type: 'range', min: 0, max: 0.5, step: 0.01, group: 'Costs' },
    { key: 'lastExtra', label: 'Extra work on the last stage (LM head + loss)', type: 'range', min: 0, max: 0.6, step: 0.05, group: 'Costs', show: fmt.pct },
  ];
}
function rebuild() { controls(ctl, fields(), s, () => render()); }

// ---------- simulator ----------
function simulate(kind, p, m, v0, comm, lastExtra, bwdRatio, zbExtra = 0) {
  const v = kind === 'interleaved' ? v0 : 1;
  const V = p * v;
  const split = kind === 'zb';
  const scale = (vs) => (vs === V - 1 ? 1 + lastExtra : 1);
  const dur = (op) => {
    const base = 1 / v * scale(op.vs);
    if (op.t === 'F') return base;
    if (op.t === 'B') return split ? base * (bwdRatio / 2) : base * bwdRatio;
    return base * (bwdRatio / 2); // W
  };
  const stageOf = (vs) => vs % p;
  const key = (t, mb, vs) => `${t}${mb}.${vs}`;
  const end = new Map();
  const depReady = (op) => {
    if (op.t === 'F') {
      if (op.vs === 0) return 0;
      const e = end.get(key('F', op.mb, op.vs - 1)); return e === undefined ? null : e + comm;
    }
    if (op.t === 'B') {
      if (op.vs === V - 1) { const e = end.get(key('F', op.mb, op.vs)); return e === undefined ? null : e; }
      const e = end.get(key('B', op.mb, op.vs + 1)); return e === undefined ? null : e + comm;
    }
    const e = end.get(key('B', op.mb, op.vs)); return e === undefined ? null : e;
  };
  const rows = Array.from({ length: p }, () => []);
  const free = new Array(p).fill(0);
  const place = (st, op, start) => { const e = start + dur(op); end.set(key(op.t, op.mb, op.vs), e); free[st] = e; rows[st].push({ ...op, start, end: e }); };

  if (kind !== 'zb') {
    const lists = [];
    for (let st = 0; st < p; st++) {
      const L = [];
      if (kind === 'gpipe') {
        for (let i = 0; i < m; i++) L.push({ t: 'F', mb: i, vs: st });
        for (let i = 0; i < m; i++) L.push({ t: 'B', mb: i, vs: st });
      } else if (kind === '1f1b') {
        const warm = Math.min(p - st - 1, m);
        let f = 0, b = 0;
        for (; f < warm; f++) L.push({ t: 'F', mb: f, vs: st });
        while (f < m) { L.push({ t: 'F', mb: f++, vs: st }); L.push({ t: 'B', mb: b++, vs: st }); }
        while (b < m) L.push({ t: 'B', mb: b++, vs: st });
      } else {
        const total = m * v;
        const fo = (k) => ({ t: 'F', mb: Math.floor(k / (p * v)) * p + (k % p), vs: (Math.floor(k / p) % v) * p + st });
        const bo = (k) => ({ t: 'B', mb: Math.floor(k / (p * v)) * p + (k % p), vs: (v - 1 - (Math.floor(k / p) % v)) * p + st });
        const warm = Math.min((p - st - 1) * 2 + (v - 1) * p, total);
        let f = 0, b = 0;
        for (; f < warm; f++) L.push(fo(f));
        while (f < total) { L.push(fo(f++)); L.push(bo(b++)); }
        while (b < total) L.push(bo(b++));
      }
      lists.push(L);
    }
    const idx = new Array(p).fill(0);
    let left = lists.reduce((a, L) => a + L.length, 0);
    while (left > 0) {
      let progressed = false;
      for (let st = 0; st < p; st++) {
        while (idx[st] < lists[st].length) {
          const op = lists[st][idx[st]];
          const r = depReady(op);
          if (r === null) break;
          place(st, op, Math.max(free[st], r)); idx[st]++; left--; progressed = true;
        }
      }
      if (!progressed) return { error: 'This schedule deadlocks for these settings.' };
    }
  } else {
    // greedy list scheduling; W ops fill gaps; at most p - st + zbExtra micro-batches of activations held until their W runs.
    // The ZB paper's hand-built ZB-H1 order beats this greedy order at the same memory; raise zbExtra to see the memory/bubble trade.
    const nextF = new Array(p).fill(0);
    const pendB = Array.from({ length: p }, () => new Set());
    const pendW = Array.from({ length: p }, () => []);
    const inflight = new Array(p).fill(0);
    let left = 3 * m * p;
    while (left > 0) {
      let best = null;
      for (let st = 0; st < p; st++) {
        const cands = [];
        if (nextF[st] < m && inflight[st] < p - st + zbExtra) { const op = { t: 'F', mb: nextF[st], vs: st }; const r = depReady(op); if (r !== null) cands.push([op, Math.max(free[st], r)]); }
        for (let mb = 0; mb < m; mb++) if (!pendB[st].has(mb) && end.has(key('F', mb, st)) && !end.has(key('B', mb, st))) {
          const op = { t: 'B', mb, vs: st }; const r = depReady(op); if (r !== null) cands.push([op, Math.max(free[st], r)]);
        }
        cands.sort((a, b) => a[1] - b[1] || (a[0].t === 'B' ? -1 : 1));
        let pick = cands[0];
        if (pendW[st].length) {
          const w = pendW[st][0];
          const wop = { t: 'W', mb: w, vs: st };
          const wStart = Math.max(free[st], depReady(wop));
          if (!pick || wStart + dur(wop) <= pick[1] + 1e-9 || (nextF[st] >= m && cands.length === 0)) pick = [wop, wStart];
        }
        if (pick && (!best || pick[1] < best[2] - 1e-12)) best = [st, pick[0], pick[1]];
      }
      if (!best) return { error: 'Scheduler stalled.' };
      const [st, op, start] = best;
      place(st, op, start); left--;
      if (op.t === 'F') { nextF[st]++; inflight[st]++; }
      if (op.t === 'B') { pendW[st].push(op.mb); }
      if (op.t === 'W') { pendW[st].shift(); inflight[st]--; }
    }
  }
  // stats
  const makespan = Math.max(...rows.flat().map((o) => o.end));
  const busy = rows.map((r) => r.reduce((a, o) => a + (o.end - o.start), 0));
  const bubble = 1 - busy.reduce((a, b) => a + b, 0) / (p * makespan);
  const peak = rows.map((r) => {
    const ev = [];
    for (const o of r) { if (o.t === 'F') ev.push([o.end, +1 / v]); if ((!split && o.t === 'B') || o.t === 'W') ev.push([o.end, -1 / v]); }
    ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let c = 0, mx = 0; for (const [, d] of ev) { c += d; mx = Math.max(mx, c); } return mx;
  });
  return { rows, makespan, bubble, peak, v };
}

function render() {
  const errs = [], warns = [];
  if (s.schedule === 'interleaved' && s.m % s.p) errs.push(`Interleaved 1F1B needs the micro-batch count (${s.m}) to be a multiple of the stage count (${s.p}).`);
  if (s.m < s.p) warns.push(`Only ${s.m} micro-batches for ${s.p} stages: some GPUs never run at the same time as others.`);
  if (errs.length) { out.replaceChildren(messages(errs, warns)); return; }
  const r = simulate(s.schedule, s.p, s.m, s.v, s.comm, s.lastExtra, s.bwdRatio, s.zbExtra);
  if (r.error) { out.replaceChildren(messages([r.error], warns)); return; }
  const kinds = { F: { label: 'forward', color: '#2a6fdb' }, F2: { label: 'forward (2nd chunk+)', color: '#7fa8ea' }, B: { label: s.schedule === 'zb' ? 'backward: input grad (B)' : 'backward', color: '#e8833a' }, B2: { label: 'backward (2nd chunk+)', color: '#f2b27f' }, W: { label: 'backward: weight grad (W)', color: '#2e9e6b' } };
  const grows = r.rows.map((ops, st) => ({ label: `GPU ${st}`, blocks: ops.map((o) => ({ start: o.start, end: o.end, kind: o.t + (o.vs >= s.p && o.t !== 'W' ? '2' : ''), text: String(o.mb) })) }));
  const formula = s.schedule === 'interleaved' ? (s.p - 1) / (s.v * s.m) : s.schedule === 'zb' ? null : (s.p - 1) / s.m;
  const cmp = ['gpipe', '1f1b', 'interleaved', 'zb'].map((k) => {
    if (k === 'interleaved' && s.m % s.p) return [k, '—', '—', '—'];
    const x = simulate(k, s.p, s.m, s.v, s.comm, s.lastExtra, s.bwdRatio, s.zbExtra);
    if (x.error) return [k, x.error, '', ''];
    return [{ gpipe: 'GPipe', '1f1b': '1F1B', interleaved: `Interleaved (v=${s.v})`, zb: `Zero-bubble (+${s.zbExtra})` }[k], fmt.pct(x.bubble), x.makespan.toFixed(2), Math.max(...x.peak).toFixed(1)];
  });
  out.replaceChildren(
    messages([], warns),
    section('Result', stats([
      ['step time (forward = 1)', r.makespan.toFixed(2)], ['idle share (bubble)', fmt.pct(r.bubble), r.bubble > 0.2 ? 'warn' : 'good'],
      ['(S−1)/(m+S−1) for reference', fmt.pct((s.p - 1) / (s.m + s.p - 1))], formula !== null ? ['bubble / ideal from the formula', fmt.pct(formula)] : ['paper ZB-H1 target: 1/3 of the 1F1B bubble', 'greedy here'],
      ['peak micro-batches held, GPU 0', r.peak[0].toFixed(1)], ['peak on last GPU', r.peak[s.p - 1].toFixed(1)],
    ])),
    section('Timeline (numbers are micro-batch ids)', gantt(grows, { kinds, unitLabel: 'time in units of one micro-batch forward on one stage' })),
    section('All schedules at these settings', table(['Schedule', 'Bubble', 'Step time', 'Peak activations (micro-batches, GPU 0)'], cmp)),
  );
}
rebuild(); render();
