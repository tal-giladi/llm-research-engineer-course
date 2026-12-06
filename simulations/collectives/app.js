// 21.1 Collectives: ring / tree / hierarchical cost, NCCL bus bandwidth, and a step-by-step ring all-reduce.
import { el, fmt, controls, stats, table, lineChart, section, shell, messages } from '../common/ui.js';
import { GPU_DEFAULTS, NET_DEFAULTS, gpuFields, netFields, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { collectiveTime, GB } from '../common/engine.js';

const D = { ...GPU_DEFAULTS, ...NET_DEFAULTS, op: 'all-reduce', n: 8, sizeMB: 256, step: 0, hier: true };
const s = initState(D);
const { ctl, out } = shell({ title: 'Collectives — ring, tree and hierarchical cost', refs: '09.1 (ring all-reduce), 09.2 (all-gather / reduce-scatter), 09.3 §5 (all-to-all)' });

const OPS = [['all-reduce', 'All-reduce (ring)'], ['tree-all-reduce', 'All-reduce (tree)'], ['all-gather', 'All-gather'], ['reduce-scatter', 'Reduce-scatter'], ['all-to-all', 'All-to-all']];
function fields() {
  return [
    { key: 'op', label: 'Collective', type: 'select', group: 'Collective', options: OPS },
    { key: 'n', label: 'GPUs in the group', type: 'select', group: 'Collective', options: [2, 4, 8, 16, 32, 64, 72, 128, 256, 512, 1024, 4096, 16384].map((x) => [x, String(x)]) },
    { key: 'sizeMB', label: 'Message size per GPU (MB)', type: 'select', group: 'Collective', options: [0.0625, 0.25, 1, 4, 16, 64, 256, 1024, 4096].map((x) => [x, x < 1 ? `${x * 1024} KB` : `${x} MB`]) },
    { key: 'hier', label: 'Hierarchical when the group leaves the NVLink domain', type: 'check', group: 'Collective', help: 'Reduce-scatter inside each node, all-reduce across nodes on 1/local of the data, all-gather inside.' },
    ...gpuFields(), ...netFields(),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); if (k === 'n') s.step = 0; render(); }

function linkFor(n, gpu, net) {
  const intra = n <= gpu.domain;
  if (intra) return { name: 'NVLink', bw: gpu.scaleUpGBs * GB * net.scaleUpEff, a: net.alphaUpUs * 1e-6 };
  const nodes = Math.min(n, Math.ceil(n / gpu.domain)); // ring hops that cross the network; the rest are NVLink
  return { name: 'network', bw: gpu.nicGBs * GB * net.scaleOutEff, a: ((n - nodes) * net.alphaUpUs + nodes * net.alphaOutUs) * 1e-6 / n };
}

function timeOf(op, bytes, n, gpu, net, hier) {
  if (n <= gpu.domain || !hier || (op !== 'all-reduce' && op !== 'tree-all-reduce')) {
    const L = linkFor(n, gpu, net);
    return { t: collectiveTime(op, bytes, n, L.bw, L.a), how: L.name };
  }
  const local = gpu.domain, nodes = Math.ceil(n / local);
  const up = linkFor(local, gpu, net), dn = linkFor(n, gpu, net);
  const inner = op === 'tree-all-reduce' ? 'tree-all-reduce' : 'all-reduce';
  const t = collectiveTime('reduce-scatter', bytes, local, up.bw, up.a)
    + collectiveTime(inner, bytes / local, nodes, dn.bw, dn.a)
    + collectiveTime('all-gather', bytes, local, up.bw, up.a);
  return { t, how: `hierarchical: NVLink ×${local}, network ×${nodes}` };
}

const FACTOR = { 'all-reduce': (n) => 2 * (n - 1) / n, 'tree-all-reduce': () => 2, 'all-gather': (n) => (n - 1) / n, 'reduce-scatter': (n) => (n - 1) / n, 'all-to-all': (n) => (n - 1) / n };

function ringState(n, steps) {
  // mask[g][c]: which GPUs' contributions chunk c on GPU g currently holds
  let mask = Array.from({ length: n }, (_, g) => Array.from({ length: n }, () => 1 << g));
  for (let k = 1; k <= steps; k++) {
    const next = mask.map((r) => r.slice());
    for (let g = 0; g < n; g++) {
      const to = (g + 1) % n;
      if (k <= n - 1) { const c = ((g - k + 1) % n + n) % n; next[to][c] = mask[to][c] | mask[g][c]; }
      else { const c = ((g - (k - n + 1) + 2) % n + n) % n; next[to][c] = mask[g][c]; }
    }
    mask = next;
  }
  return mask;
}

function ringDemo() {
  const n = 4, st = s.step, full = (1 << n) - 1;
  const mask = ringState(n, st);
  const label = (x) => (x === full ? 'Σ all 4' : x.toString(2).split('').filter((b) => b === '1').length > 1 ? 'Σ GPUs ' + [0, 1, 2, 3].filter((i) => x & (1 << i)).join('+') : 'own');
  const cells = mask.map((r, g) => [`GPU ${g}`, ...r.map(label)]);
  const phase = st === 0 ? 'start: every GPU holds its own 4 chunks' : st <= n - 1 ? `reduce-scatter step ${st} of ${n - 1}: each GPU sends one chunk to its right neighbour, which adds it` : `all-gather step ${st - n + 1} of ${n - 1}: finished chunks are copied around the ring`;
  const btns = el('div', { class: 'row' },
    el('button', { class: 'ghost', text: '◀ step', onclick: () => { s.step = Math.max(0, s.step - 1); render(); } }),
    el('button', { text: 'step ▶', onclick: () => { s.step = Math.min(2 * (n - 1), s.step + 1); render(); } }),
    el('span', { class: 'note', text: `${st} / ${2 * (n - 1)} — ${phase}` }));
  return section('Ring all-reduce on 4 GPUs, chunk by chunk', btns, table(['', 'chunk 0', 'chunk 1', 'chunk 2', 'chunk 3'], cells),
    el('p', { class: 'note', text: 'Each step every GPU sends 1/n of its buffer. 2(n−1) steps × 1/n gives the 2(n−1)/n factor.' }));
}

function render() {
  const gpu = gpuFromState(s), net = netFromState(s);
  const bytes = s.sizeMB * 1024 * 1024;
  const r = timeOf(s.op, bytes, s.n, gpu, net, s.hier);
  const algbw = bytes / r.t, busbw = algbw * FACTOR[s.op](s.n);
  const warns = [];
  if (s.n > gpu.domain) warns.push(`${s.n} GPUs is more than one ${gpu.domain}-GPU NVLink domain: the slow link sets the pace.`);
  if (s.op === 'all-to-all' && s.n > gpu.domain) warns.push('All-to-all cannot be made hierarchical the same way: every GPU must reach every other one over the network.');
  const sizes = [0.0625, 0.25, 1, 4, 16, 64, 256, 1024, 4096];
  const ser = [['all-reduce', 'ring all-reduce'], ['tree-all-reduce', 'tree all-reduce'], ['all-gather', 'all-gather']].map(([op, name]) => ({
    name, pts: sizes.map((mb) => [mb, timeOf(op, mb * 1048576, s.n, gpu, net, s.hier).t * 1e3]),
  }));
  const ns = [2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096];
  const scale = [{ name: 'ring all-reduce', pts: ns.map((n) => [n, timeOf('all-reduce', bytes, n, gpu, net, false).t * 1e3]) },
    { name: 'hierarchical ring', pts: ns.map((n) => [n, timeOf('all-reduce', bytes, n, gpu, net, true).t * 1e3]) },
    { name: 'tree all-reduce', pts: ns.map((n) => [n, timeOf('tree-all-reduce', bytes, n, gpu, net, true).t * 1e3]) }];
  out.replaceChildren(
    messages([], warns),
    section('Result', stats([
      ['time', fmt.time(r.t)], ['runs over', r.how], ['algorithm bandwidth', fmt.bytes(algbw) + '/s'], ['bus bandwidth (nccl-tests)', fmt.bytes(busbw) + '/s'],
      ['bytes each GPU sends', fmt.bytes(bytes * FACTOR[s.op](s.n))],
      ['latency share', fmt.pct(1 - timeOf(s.op, bytes, s.n, gpu, { ...net, alphaUpUs: 0, alphaOutUs: 0 }, s.hier).t / r.t)],
    ])),
    section('Time against message size (log–log)', lineChart(ser, { xlabel: 'MB per GPU', ylabel: 'ms', logx: true, logy: true, xfmt: (x) => (x < 1 ? x * 1024 + 'K' : x + 'M'), yfmt: (y) => (y < 1 ? y.toFixed(3) : y.toFixed(1)) })),
    section('Time against group size at this message size', lineChart(scale, { xlabel: 'GPUs', ylabel: 'ms', logx: true, xfmt: String, yfmt: (y) => y.toFixed(2), marks: [{ x: gpu.domain }] }),
      el('p', { class: 'note', text: 'Dashed line: the NVLink domain boundary.' })),
    ringDemo(),
  );
}
rebuild(); render();
