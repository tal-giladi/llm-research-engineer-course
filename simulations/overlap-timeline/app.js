// 21.7 Overlap: one GPU's step as three streams (compute, NVLink, network). Toggle each overlap and watch exposed time.
import { el, fmt, controls, stats, gantt, section, shell, messages } from '../common/ui.js';
import { MODEL_DEFAULTS, GPU_DEFAULTS, NET_DEFAULTS, modelFields, gpuFields, netFields, modelFromState, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { modelStats, attnFlopsPerTokenFwd, collectiveTime, groupLink, TB } from '../common/engine.js';

const D = { ...MODEL_DEFAULTS, ...GPU_DEFAULTS, ...NET_DEFAULTS, model: 'llama3-8b', dp: 64, tp: 1, sharding: 'ddp', microBatches: 4, seq: 4096, microBatch: 1,
  dpOverlap: true, bucketMB: 25, prefetch: true, tpOverlap: false, kernelEff: 0.7, gradBytes: 2 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Overlap — hiding communication under compute', refs: '09.1 (DDP buckets), 09.2 (FSDP all-gather / reduce-scatter, prefetch), 09.3 §2 and §6 (TP comm, overlap), 09.4 (no_sync)' });

function fields() {
  return [
    { key: 'sharding', label: 'Data parallel flavour', type: 'select', group: 'Setup', options: [['ddp', 'DDP / ZeRO-1 (all-reduce once per step)'], ['fsdp', 'FSDP / ZeRO-3 (gather + reduce-scatter per layer)']] },
    { key: 'dp', label: 'Data-parallel GPUs', type: 'select', group: 'Setup', options: [2, 8, 16, 64, 256, 1024].map((x) => [x, String(x)]) },
    { key: 'tp', label: 'Tensor parallel', type: 'select', group: 'Setup', options: [1, 2, 4, 8].map((x) => [x, String(x)]) },
    { key: 'microBatches', label: 'Micro-batches per step', type: 'select', group: 'Setup', options: [1, 2, 4, 8].map((x) => [x, String(x)]) },
    { key: 'seq', label: 'Sequence length', type: 'number', min: 128, group: 'Setup' },
    { key: 'dpOverlap', label: 'DDP: launch buckets during backward', type: 'check', group: 'Overlap' },
    { key: 'bucketMB', label: 'DDP bucket size (MB)', type: 'select', group: 'Overlap', options: [5, 25, 100, 1000].map((x) => [x, String(x)]) },
    { key: 'prefetch', label: 'FSDP: prefetch next layer\'s weights', type: 'check', group: 'Overlap' },
    { key: 'tpOverlap', label: 'TP: overlap all-reduce with GEMM chunks', type: 'check', group: 'Overlap' },
    { key: 'kernelEff', label: 'Matmul efficiency', type: 'range', min: 0.3, max: 0.9, step: 0.05, group: 'Overlap', show: fmt.pct },
    ...modelFields({ moe: false }), ...gpuFields(), ...netFields(),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); render(); }

function render() {
  const m = modelFromState(s), gpu = gpuFromState(s), net = netFromState(s);
  const st = modelStats(m), L = m.layers, t = s.tp;
  const tok = s.seq * s.microBatch;
  const layerParams = (st.attn + st.dense) / t;
  const fwdFlops = (2 * layerParams * t + attnFlopsPerTokenFwd(m, s.seq)) * tok / t;
  const peak = gpu.tflops.bf16 * TB * s.kernelEff;
  const tf = fwdFlops / peak, tb = 2 * tf;
  const tpL = groupLink(1, t, gpu, net), dpL = groupLink(t, s.dp, gpu, net);
  const tpc = t > 1 ? 2 * collectiveTime('all-reduce', tok * m.hidden * 2, t, tpL.bw, tpL.alpha) : 0; // per layer per pass
  const ag = s.sharding === 'fsdp' ? collectiveTime('all-gather', layerParams * 2, s.dp, dpL.bw, dpL.alpha) : 0;
  const rs = s.sharding === 'fsdp' ? collectiveTime('reduce-scatter', layerParams * s.gradBytes, s.dp, dpL.bw, dpL.alpha) : 0;
  const comp = [], tpRow = [], dpRow = [];
  let c = 0, tpFree = 0, dpFree = 0;
  const run = (dur, kind, text, tpDur) => {
    const start = c;
    if (tpDur > 0 && s.tpOverlap) { const cEnd = start + dur; const tEnd = start + tpDur; tpRow.push({ start, end: tEnd, kind: 'tp' }); comp.push({ start, end: cEnd, kind, text }); c = Math.max(cEnd, start + Math.max(0, tpDur - 0.85 * dur) + dur); tpFree = tEnd; }
    else { comp.push({ start, end: start + dur, kind, text }); c = start + dur; if (tpDur > 0) { tpRow.push({ start: c, end: c + tpDur, kind: 'tp' }); comp.push({ start: c, end: c + tpDur, kind: 'wait' }); c += tpDur; tpFree = c; } }
  };
  let exposedDp = 0;
  for (let mb = 0; mb < s.microBatches; mb++) {
    const last = mb === s.microBatches - 1;
    // forward
    let agEnd = [];
    for (let i = 0; i < L; i++) {
      if (s.sharding === 'fsdp') {
        const issue = s.prefetch ? (i === 0 ? Math.max(c, dpFree) : Math.max(dpFree, comp.length ? comp[comp.length - 1].start : 0)) : Math.max(c, dpFree);
        dpRow.push({ start: issue, end: issue + ag, kind: 'ag' }); dpFree = issue + ag; agEnd[i] = dpFree;
        if (agEnd[i] > c) { comp.push({ start: c, end: agEnd[i], kind: 'wait' }); exposedDp += agEnd[i] - c; c = agEnd[i]; }
      }
      run(tf, 'fwd', i % 8 === 0 ? `F${i}` : '', tpc);
    }
    // backward
    let filled = 0;
    for (let i = L - 1; i >= 0; i--) {
      if (s.sharding === 'fsdp') {
        const issue = s.prefetch ? Math.max(dpFree, c - tb) : Math.max(c, dpFree);
        const e = Math.max(issue, dpFree) + ag; dpRow.push({ start: e - ag, end: e, kind: 'ag' }); dpFree = e;
        if (e > c) { comp.push({ start: c, end: e, kind: 'wait' }); exposedDp += e - c; c = e; }
      }
      run(tb, 'bwd', i % 8 === 0 ? `B${i}` : '', tpc);
      if (s.sharding === 'fsdp') { const st0 = Math.max(c, dpFree); dpRow.push({ start: st0, end: st0 + rs, kind: 'rs' }); dpFree = st0 + rs; }
      else if (last && s.dpOverlap) {
        filled += layerParams * s.gradBytes;
        const bucket = s.bucketMB * 1048576;
        while (filled >= bucket || (i === 0 && filled > 0)) {
          const size = Math.min(bucket, filled); filled -= size;
          const d = collectiveTime('all-reduce', size, s.dp, dpL.bw, dpL.alpha); const st0 = Math.max(c, dpFree);
          dpRow.push({ start: st0, end: st0 + d, kind: 'ar' }); dpFree = st0 + d;
        }
      }
    }
    if (last && s.sharding === 'ddp' && !s.dpOverlap) {
      const total = L * layerParams * s.gradBytes;
      const bucket = s.bucketMB * 1048576;
      for (let done = 0; done < total; done += bucket) { const d = collectiveTime('all-reduce', Math.min(bucket, total - done), s.dp, dpL.bw, dpL.alpha); const st0 = Math.max(c, dpFree); dpRow.push({ start: st0, end: st0 + d, kind: 'ar' }); dpFree = st0 + d; }
    }
  }
  if (dpFree > c) { comp.push({ start: c, end: dpFree, kind: 'wait' }); exposedDp += dpFree - c; c = dpFree; }
  const optT = (st.total / t / (s.sharding === 'fsdp' ? s.dp : 1)) * 16 * 2 / (gpu.hbmTBs * TB * 0.8);
  comp.push({ start: c, end: c + optT, kind: 'opt', text: 'opt' }); c += optT;
  const busy = comp.filter((b) => b.kind !== 'wait').reduce((a, b) => a + b.end - b.start, 0);
  const waits = comp.filter((b) => b.kind === 'wait').reduce((a, b) => a + b.end - b.start, 0);
  const warns = [];
  if (t > gpu.domain) warns.push(`TP ${t} crosses the NVLink domain.`);
  if (s.sharding === 'fsdp' && ag > tf) warns.push(`One layer's all-gather (${fmt.time(ag)}) takes longer than its forward (${fmt.time(tf)}): prefetch cannot hide it. Bigger micro-batches or fewer DP ranks per shard group (HSDP) help.`);
  const kinds = { fwd: { label: 'forward', color: '#2a6fdb' }, bwd: { label: 'backward', color: '#1d4fa0' }, wait: { label: 'GPU waiting on communication', color: '#b42318' }, opt: { label: 'optimizer step', color: '#7a7f8a' },
    tp: { label: 'TP all-reduce (NVLink)', color: '#8a63d2' }, ar: { label: 'DDP bucket all-reduce', color: '#e8833a' }, ag: { label: 'FSDP all-gather', color: '#2e9e6b' }, rs: { label: 'FSDP reduce-scatter', color: '#d4a514' } };
  out.replaceChildren(
    messages([], warns),
    section('One step on one GPU', stats([
      ['step time', fmt.time(c)], ['compute busy', fmt.pct(busy / c), busy / c < 0.8 ? 'warn' : 'good'], ['GPU waiting on comm', fmt.time(waits), waits > 0.1 * c ? 'bad' : ''],
      ['forward of one layer', fmt.time(tf)], ['TP comm per layer pass', fmt.time(tpc)], s.sharding === 'fsdp' ? ['all-gather per layer', fmt.time(ag)] : ['DP link', dpL.intra ? 'NVLink' : 'network'],
    ])),
    section('Timeline', gantt([{ label: 'compute', blocks: comp }, { label: 'NVLink', blocks: tpRow }, { label: 'network', blocks: dpRow }], { kinds, unitLabel: fmt.time(c) })),
    el('p', { class: 'note', text: 'Red on the compute row is time the GPU stalls for a collective. Each toggle on the left removes one kind of red.' }),
  );
}
rebuild(); render();
