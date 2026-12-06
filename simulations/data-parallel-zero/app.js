// 21.2 Data parallelism and ZeRO / FSDP: memory and communication of the four stages side by side.
import { el, fmt, controls, stats, table, stackBar, section, shell, messages, gantt } from '../common/ui.js';
import { MODEL_DEFAULTS, GPU_DEFAULTS, NET_DEFAULTS, modelFields, gpuFields, netFields, modelFromState, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { trainStep, modelStats, DEFAULT_TRAIN, GB, collectiveTime, groupLink } from '../common/engine.js';

const D = { ...MODEL_DEFAULTS, ...GPU_DEFAULTS, ...NET_DEFAULTS, model: 'llama3-8b', gpus: 64, seq: 4096, microBatch: 1, accum: 4,
  zero: 1, recompute: 'selective', gradBytes: 4, optBytes: 12, dpOverlap: true, bucketMB: 25, kernelEff: 0.7 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Data parallelism and ZeRO / FSDP', refs: '09.1 (DDP, all-reduce, buckets), 09.2 (ZeRO 1/2/3, FSDP), 09.4 (accumulation and no_sync)' });

function fields() {
  return [
    { key: 'gpus', label: 'Data-parallel GPUs', type: 'select', group: 'Data parallel', options: [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024].map((x) => [x, String(x)]) },
    { key: 'zero', label: 'Highlighted stage', type: 'select', group: 'Data parallel', options: [[0, 'DDP'], [1, 'ZeRO-1'], [2, 'ZeRO-2'], [3, 'ZeRO-3 / FSDP']] },
    { key: 'seq', label: 'Sequence length', type: 'number', min: 128, group: 'Batch' },
    { key: 'microBatch', label: 'Micro-batch per GPU', type: 'select', group: 'Batch', options: [1, 2, 4, 8, 16].map((x) => [x, String(x)]) },
    { key: 'accum', label: 'Gradient accumulation steps', type: 'select', group: 'Batch', options: [1, 2, 4, 8, 16, 32].map((x) => [x, String(x)]) },
    { key: 'recompute', label: 'Activation recompute', type: 'select', group: 'Memory', options: [['none', 'None'], ['selective', 'Selective'], ['full', 'Full']] },
    { key: 'gradBytes', label: 'Gradient buffer', type: 'select', group: 'Memory', options: [[4, 'FP32'], [2, 'BF16']] },
    { key: 'optBytes', label: 'Optimizer bytes / param', type: 'select', group: 'Memory', options: [[12, 'AdamW FP32 master+m+v (12)'], [8, 'BF16 m,v or Muon (8)'], [6, '8-bit Adam (6)']] },
    { key: 'dpOverlap', label: 'Overlap gradient sync with backward', type: 'check', group: 'Communication' },
    { key: 'bucketMB', label: 'DDP bucket size (MB)', type: 'select', group: 'Communication', options: [1, 5, 25, 100, 500].map((x) => [x, String(x)]) },
    { key: 'kernelEff', label: 'Matmul efficiency', type: 'range', min: 0.3, max: 0.9, step: 0.05, group: 'Communication', show: fmt.pct },
    ...modelFields({ moe: false }), ...gpuFields(), ...netFields(),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); render(); }

function cfg(zero) {
  return { ...DEFAULT_TRAIN, gpus: s.gpus, tp: 1, pp: 1, cp: 1, ep: 1, seq: s.seq, microBatch: s.microBatch, globalBatch: s.gpus * s.microBatch * s.accum,
    zero, recompute: s.recompute, gradBytes: s.gradBytes, optBytes: s.optBytes, dpOverlap: s.dpOverlap, kernelEff: s.kernelEff, reserveGB: 5, schedule: '1f1b', vpp: 1 };
}

function bucketTimeline(m, gpu, net, r) {
  // last micro-batch backward on one GPU, layers back to front, buckets fire when full
  const st = modelStats(m);
  const L = m.layers;
  const bwdPerLayer = (r.compute / r.mb) * 2 / 3 / L;
  const gradPerLayer = (st.attn + st.dense) * s.gradBytes;
  const link = groupLink(1, s.gpus, gpu, net);
  const comp = [], comm = [];
  let t = 0, commFree = 0, filled = 0, bucketNo = 0;
  const bucket = s.bucketMB * 1048576;
  for (let i = L - 1; i >= 0; i--) {
    comp.push({ start: t, end: t + bwdPerLayer, kind: 'bwd', text: i % 4 === 0 ? `L${i}` : '' });
    t += bwdPerLayer; filled += gradPerLayer;
    while (filled >= bucket || (i === 0 && filled > 0)) {
      const size = Math.min(bucket, filled); filled -= size;
      const dur = collectiveTime('all-reduce', size, s.gpus, link.bw, link.alpha);
      const start = s.dpOverlap ? Math.max(t, commFree) : Math.max(t, commFree, i === 0 ? t : Infinity);
      if (!Number.isFinite(start)) { filled += size; break; }
      comm.push({ start, end: start + dur, kind: 'ar', text: '' }); commFree = start + dur; bucketNo++;
    }
  }
  if (!s.dpOverlap) { // everything after the backward
    let c0 = t; comm.length = 0; const total = L * gradPerLayer;
    for (let done = 0; done < total; done += bucket) { const dur = collectiveTime('all-reduce', Math.min(bucket, total - done), s.gpus, link.bw, link.alpha); comm.push({ start: c0, end: c0 + dur, kind: 'ar' }); c0 += dur; }
    commFree = c0;
  }
  const end = Math.max(t, commFree);
  return { el: gantt([{ label: 'compute', blocks: comp }, { label: 'NCCL', blocks: comm }], { kinds: { bwd: { label: 'backward of a layer', color: '#2a6fdb' }, ar: { label: 'bucket all-reduce', color: '#e8833a' } }, unitLabel: `${fmt.time(end)} total, ${fmt.time(Math.max(0, end - t))} exposed` }), exposed: end - t, buckets: comm.length };
}

function render() {
  const m = modelFromState(s), gpu = gpuFromState(s), net = netFromState(s);
  const rs = [0, 1, 2, 3].map((z) => trainStep(m, cfg(z), gpu, net));
  const cap = gpu.hbmGB * GB;
  const sel = rs[s.zero];
  const warns = [];
  if (s.gpus > gpu.domain) warns.push(`The DP group spans ${Math.ceil(s.gpus / gpu.domain)} nodes: gradient sync runs at network speed (${gpu.nicGBs} GB/s per GPU).`);
  const rows = rs.map((r, z) => [['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP'][z], fmt.bytes(r.mem.weights), fmt.bytes(r.mem.grads), fmt.bytes(r.mem.optim), fmt.bytes(r.mem.acts),
    fmt.bytes(r.mem.total), r.mem.total <= cap ? 'yes' : 'no', fmt.time(r.comm.dp), fmt.time(r.comm.dpExposed), fmt.time(r.step), fmt.pct(r.mfu)]);
  const tl = bucketTimeline(m, gpu, net, sel);
  out.replaceChildren(
    messages(sel.mem.total > cap ? [`${['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'][s.zero]} needs ${fmt.bytes(sel.mem.total)}; the GPU has ${gpu.hbmGB} GB.`] : [], warns),
    section('Selected stage', stats([
      ['memory / GPU', fmt.bytes(sel.mem.total), sel.mem.total > cap ? 'bad' : 'good'], ['step time', fmt.time(sel.step)], ['tokens / s', fmt.num(sel.tokensPerS)], ['MFU', fmt.pct(sel.mfu)],
      ['global batch (sequences)', String(s.gpus * s.microBatch * s.accum)], ['DP comm per step', fmt.time(sel.comm.dp)], ['exposed', fmt.time(sel.comm.dpExposed)],
    ])),
    section('Memory per GPU, stage by stage', ...rs.map((r, z) => el('div', {}, el('p', { class: 'note', text: ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP'][z] }),
      stackBar([['weights', r.mem.weights], ['gradients', r.mem.grads], ['optimizer', r.mem.optim], ['gather buffers', r.mem.gatherBuf], ['activations', r.mem.acts], ['reserve', r.mem.reserve]], cap)))),
    section('Comparison', table(['Stage', 'Weights', 'Grads', 'Optimizer', 'Activations', 'Total', 'Fits', 'DP comm', 'Exposed', 'Step', 'MFU'], rows, { highlight: s.zero })),
    section(`Gradient buckets during the last micro-batch's backward (${tl.buckets} buckets)`, tl.el,
      el('p', { class: 'note', text: 'Earlier micro-batches run under no_sync with DDP and ZeRO-1, so only the last backward can hide the all-reduce. ZeRO-2/3 reduce-scatter every micro-batch.' })),
  );
}
rebuild(); render();
