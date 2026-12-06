// 21.5 Context parallelism: ring attention steps, contiguous vs zigzag load balance, ring vs Ulysses.
import { el, fmt, controls, stats, table, lineChart, section, shell, messages, PALETTE } from '../common/ui.js';
import { MODEL_DEFAULTS, GPU_DEFAULTS, NET_DEFAULTS, modelFields, gpuFields, netFields, modelFromState, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { kvElemsPerTokenLayer, collectiveTime, groupLink, activationBytesPerLayer, DEFAULT_TRAIN, TB } from '../common/engine.js';

const D = { ...MODEL_DEFAULTS, ...GPU_DEFAULTS, ...NET_DEFAULTS, cp: 4, tp: 2, seq: 131072, split: 'zigzag', causal: true, kernelEff: 0.6, ringStep: 0 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Context parallelism — ring attention across GPUs', refs: '09.3 §4 (ring attention, online-softmax merge, zigzag), 08.4 (FlashAttention online softmax), 12.3 (GQA)' });

function fields() {
  return [
    { key: 'cp', label: 'Context parallel degree', type: 'select', group: 'Context parallel', options: [1, 2, 4, 8, 16, 32].map((x) => [x, String(x)]) },
    { key: 'tp', label: 'Tensor parallel inside each CP rank', type: 'select', group: 'Context parallel', options: [1, 2, 4, 8].map((x) => [x, String(x)]), help: 'CP groups sit outside TP in the rank order, so CP × TP GPUs must share a NVLink domain to stay fast.' },
    { key: 'split', label: 'How the sequence is cut', type: 'select', group: 'Context parallel', options: [['contiguous', 'Contiguous chunks'], ['zigzag', 'Zigzag (2·CP pieces, one early + one late)']] },
    { key: 'causal', label: 'Causal mask', type: 'check', group: 'Context parallel' },
    { key: 'seq', label: 'Sequence length', type: 'select', group: 'Workload', options: [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576].map((x) => [x, fmt.num(x)]) },
    { key: 'kernelEff', label: 'Attention kernel efficiency', type: 'range', min: 0.3, max: 0.9, step: 0.05, group: 'Workload', show: fmt.pct },
    ...modelFields({ moe: false }), ...gpuFields(), ...netFields(),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); if (k === 'cp') s.ringStep = 0; render(); }

// pieces[g] = list of [start,end) token ranges owned by GPU g
function pieces(cp, T, split) {
  if (split === 'contiguous') return Array.from({ length: cp }, (_, g) => [[g * T / cp, (g + 1) * T / cp]]);
  const n = 2 * cp, w = T / n;
  return Array.from({ length: cp }, (_, g) => [[g * w, (g + 1) * w], [(n - 1 - g) * w, (n - g) * w]]);
}
// fraction of (query range × key range) pairs that the causal mask keeps
function work(q, k, causal) {
  let tot = 0;
  for (const [qa, qb] of q) for (const [ka, kb] of k) {
    if (!causal) { tot += (qb - qa) * (kb - ka); continue; }
    // count pairs (i,j) with qa<=i<qb, ka<=j<kb, j<=i
    // pairs = sum over query i of clamp(i - ka + 1, 0, kb - ka); f is linear on each segment, so the trapezoid sum is exact
    const f = (i) => Math.min(Math.max(i - ka + 1, 0), kb - ka);
    const segs = [qa, Math.min(Math.max(ka, qa), qb), Math.min(Math.max(kb, qa), qb), qb];
    for (let j = 0; j < 3; j++) { const a = segs[j], b = segs[j + 1]; if (b > a) tot += (f(a) + f(b - 1)) / 2 * (b - a); }
  }
  return tot;
}

function render() {
  const m = modelFromState(s), gpu = gpuFromState(s), net = netFromState(s);
  const cp = s.cp, T = s.seq, tp = s.tp;
  const errs = [], warns = [];
  if (T % (2 * cp)) errs.push(`Sequence ${T} is not divisible by 2·CP = ${2 * cp}.`);
  if (cp * tp > gpu.domain) warns.push(`CP × TP = ${cp * tp} GPUs is more than the ${gpu.domain}-GPU NVLink domain: the K/V ring crosses the network.`);
  if (s.causal && s.split === 'contiguous' && cp > 1) warns.push('Contiguous chunks with a causal mask: the last GPU does most of the attention while the first one waits.');
  if (errs.length) { out.replaceChildren(messages(errs, warns)); return; }
  const P = pieces(cp, T, s.split);
  // per-GPU attention work over all ring steps
  const perGpu = P.map((q) => P.reduce((a, k) => a + work(q, k, s.causal), 0));
  const maxW = Math.max(...perGpu), avgW = perGpu.reduce((a, b) => a + b, 0) / cp;
  const attnFlopsPerPair = 4 * m.heads * m.headDim / tp * 3; // QK^T + AV, fwd+bwd, per (query, key) pair per layer
  const peak = gpu.tflops.bf16 * TB * s.kernelEff;
  const attnTimeLayer = maxW * attnFlopsPerPair / peak;
  const link = groupLink(tp, cp, gpu, net);
  const kvChunk = 2 * (T / cp) * kvElemsPerTokenLayer(m) / Math.min(tp, m.kvHeads);
  const ringComm = 3 * (cp - 1) * (kvChunk / link.bw + link.alpha); // fwd K,V + bwd K,V and dK,dV
  const perStepAttn = attnTimeLayer / Math.max(1, cp);
  const perStepComm = 3 * (kvChunk / link.bw + link.alpha);
  const exposed = (cp - 1) * Math.max(0, perStepComm - perStepAttn);
  // Ulysses: 4 all-to-alls per layer fwd (Q,K,V in, O out), ×2 for bwd; heads must divide by CP
  const ulyBytes = (T / cp) * (m.heads * m.headDim * 2 + 2 * m.kvHeads * m.headDim) * 2 / tp;
  const uly = 2 * collectiveTime('all-to-all', ulyBytes, cp, link.bw, link.alpha);
  if ((m.heads / tp) % cp || (m.kvHeads / Math.min(tp, m.kvHeads)) % cp) warns.push(`Ulysses needs heads per TP rank (${m.heads / tp} query, ${Math.max(1, m.kvHeads / tp)} KV) divisible by CP ${cp}; ring attention has no such limit.`);
  const act = (c) => activationBytesPerLayer(m, { ...DEFAULT_TRAIN, tp, cp: c, seq: T, microBatch: 1, sp: true, recompute: 'none' }, false);
  // ring step table
  const st = Math.min(s.ringStep, cp - 1);
  const ring = P.map((q, g) => {
    const owner = ((g - st) % cp + cp) % cp;
    const w = work(q, P[owner], s.causal);
    const full = work(q, P[owner], false);
    return [`GPU ${g}`, `K/V from GPU ${owner}`, w === 0 ? 'skip (all masked)' : w >= full - 1 ? 'full block' : `${fmt.pct(w / full, 0)} of block`];
  });
  const bars = el('div', {}, perGpu.map((w, g) => el('div', { class: 'row' }, el('span', { class: 'note', style: 'width:52px', text: `GPU ${g}` }),
    el('div', { style: `height:14px;width:${(70 * w / maxW).toFixed(1)}%;background:${PALETTE[0]};border-radius:3px` }), el('span', { class: 'note', text: fmt.pct(w / maxW, 0) }))));
  out.replaceChildren(
    messages([], warns),
    section('Per layer (training, forward + backward)', stats([
      ['tokens per GPU', fmt.num(T / cp)], ['activations / layer / GPU', fmt.bytes(act(cp))], ['attention time (slowest GPU)', fmt.time(attnTimeLayer)],
      ['load balance (avg / max)', fmt.pct(avgW / maxW), avgW / maxW < 0.8 ? 'warn' : 'good'], ['K/V ring traffic', fmt.time(ringComm)], ['ring exposed after overlap', fmt.time(exposed), exposed > 0 ? 'warn' : 'good'],
      ['Ulysses all-to-all instead', fmt.time(uly)], ['ring runs over', link.intra ? 'NVLink' : 'network'],
    ])),
    section('Attention work per GPU', bars),
    section('Ring step by step', el('div', { class: 'row' },
      el('button', { class: 'ghost', text: '◀', onclick: () => { s.ringStep = Math.max(0, st - 1); render(); } }),
      el('button', { text: '▶', onclick: () => { s.ringStep = Math.min(cp - 1, st + 1); render(); } }),
      el('span', { class: 'note', text: `step ${st + 1} of ${cp}` })), table(['', 'holds', 'causal work this step'], ring)),
    section('Activation memory per GPU per layer as CP grows', lineChart([{ name: 'activations / layer', pts: [1, 2, 4, 8, 16, 32].map((c) => [c, act(c) / 1e9]) }], { xlabel: 'CP degree', ylabel: 'GB', logx: true, yfmt: (y) => y.toFixed(1) })),
  );
}
rebuild(); render();
